"""Online categorical prediction with explicit context and optional persistence.

This is a conservative experimental baseline, not a semantic world model. It
predicts previously observed output strings for the same registered call and
context fingerprint; it abstains on a cold or unavailable context.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import stat
import subprocess
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .prediction import OutcomePrediction


CallLike = Any
ContextFingerprint = Callable[[CallLike], str | None]


class WorkspaceFingerprint:
    """Hash caller-declared file dependencies under a fixed workspace root.

    Dependency discovery is application-specific. Paths outside the workspace,
    unreadable files, and files over ``max_file_bytes`` make the fingerprint
    unavailable, causing the predictor to abstain rather than reuse stale data.
    """

    def __init__(
        self,
        root: str | Path,
        dependencies: Callable[[CallLike], Iterable[str | Path]],
        *,
        max_file_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        if max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        self.root = Path(root).resolve()
        self.dependencies = dependencies
        self.max_file_bytes = max_file_bytes

    def __call__(self, call: CallLike) -> str | None:
        digest = hashlib.sha256()
        try:
            paths = []
            for dependency in self.dependencies(call):
                path = Path(dependency)
                if not path.is_absolute():
                    path = self.root / path
                resolved = path.resolve(strict=False)
                if not resolved.is_relative_to(self.root):
                    return None
                paths.append((resolved.relative_to(self.root).as_posix(), resolved))
            for relative, path in sorted(paths, key=lambda pair: pair[0]):
                digest.update(relative.encode("utf-8"))
                digest.update(b"\0")
                if not path.exists():
                    digest.update(b"missing\0")
                    continue
                if not path.is_file() or path.stat().st_size > self.max_file_bytes:
                    return None
                digest.update(hashlib.sha256(path.read_bytes()).digest())
                digest.update(b"\0")
        except (OSError, ValueError, RuntimeError):
            return None
        return digest.hexdigest()


class GitWorkspaceFingerprint:
    """Fingerprint Git HEAD, tracked diffs, and non-ignored untracked contents.

    This is a Git-visible workspace digest, not a complete hash of every input
    a process can observe: ignored files, environment variables, external
    services, submodule working-tree contents, and other runtime state are not
    included. If Git commands fail, data exceeds configured limits, or a
    submodule is dirty, the call returns ``None`` so predictors abstain. A
    ``ttl_seconds`` controls digest reuse (one second by default). A positive
    value admits a bounded stale-context window; verified output matching still
    gates candidate reuse, but deployments with rapidly changing workspaces can
    set it to zero to force a fresh digest on every call.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        timeout_seconds: float = 5.0,
        max_snapshot_bytes: int = 128 * 1024 * 1024,
        max_file_bytes: int = 32 * 1024 * 1024,
        ttl_seconds: float = 1.0,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if max_snapshot_bytes < 1 or max_file_bytes < 1:
            raise ValueError("snapshot size limits must be positive")
        if not math.isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("ttl_seconds must be finite and non-negative")
        self.root = Path(root).resolve()
        self.timeout_seconds = timeout_seconds
        self.max_snapshot_bytes = max_snapshot_bytes
        self.max_file_bytes = max_file_bytes
        self.ttl_seconds = ttl_seconds
        self._cache_lock = threading.Lock()
        self._cached_fingerprint: str | None = None
        self._cached_at = 0.0

    def _git(self, *args: str) -> bytes | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(self.root), *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0 or len(result.stdout) > self.max_snapshot_bytes:
            return None
        return result.stdout

    @property
    def cached_fingerprint(self) -> str | None:
        """Return the latest cached digest without performing Git I/O."""
        with self._cache_lock:
            if (
                self._cached_fingerprint is not None
                and self.ttl_seconds > 0
                and time.monotonic() - self._cached_at >= self.ttl_seconds
            ):
                return None
            return self._cached_fingerprint

    async def aget_digest(self, _call: CallLike | None = None) -> str | None:
        """Compute a workspace fingerprint without blocking an asyncio loop."""
        return await asyncio.to_thread(self.__call__, _call)

    def __call__(self, _call: CallLike | None = None) -> str | None:
        if self.ttl_seconds > 0:
            now = time.monotonic()
            with self._cache_lock:
                if (
                    self._cached_fingerprint is not None
                    and now - self._cached_at < self.ttl_seconds
                ):
                    return self._cached_fingerprint
        fingerprint = self._compute(_call)
        if fingerprint is not None and self.ttl_seconds > 0:
            with self._cache_lock:
                self._cached_fingerprint = fingerprint
                self._cached_at = time.monotonic()
        return fingerprint

    def _compute(self, _call: CallLike | None = None) -> str | None:
        head = self._git("rev-parse", "HEAD")
        diff = self._git("diff", "--no-ext-diff", "--binary", "HEAD", "--")
        untracked = self._git("ls-files", "--others", "--exclude-standard", "-z")
        submodules = self._git("submodule", "status", "--recursive")
        if head is None or diff is None or untracked is None or submodules is None:
            return None
        if any(line and line[:1] != b" " for line in submodules.splitlines()):
            # Dirty/uninitialized submodule state is not fully represented by
            # the superproject diff; abstain instead of reusing stale outcomes.
            return None

        digest = hashlib.sha256()
        digest.update(b"git-workspace-v1\0")
        digest.update(head.strip())
        digest.update(b"\0")
        digest.update(diff)
        total_bytes = len(head) + len(diff) + len(untracked)
        try:
            for raw_path in untracked.split(b"\0"):
                if not raw_path:
                    continue
                relative = os.fsdecode(raw_path)
                path = self.root / relative
                resolved = path.resolve(strict=False)
                if not resolved.is_relative_to(self.root):
                    return None
                relative_bytes = os.fsencode(relative)
                digest.update(b"untracked\0" + relative_bytes + b"\0")
                try:
                    metadata = path.lstat()
                    digest.update(str(stat.S_IMODE(metadata.st_mode)).encode() + b"\0")
                    if stat.S_ISLNK(metadata.st_mode):
                        digest.update(os.fsencode(os.readlink(path)))
                    elif stat.S_ISREG(metadata.st_mode):
                        if metadata.st_size > self.max_file_bytes:
                            return None
                        file_digest = hashlib.sha256()
                        read_bytes = 0
                        with path.open("rb") as source:
                            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                                read_bytes += len(chunk)
                                total_bytes += len(chunk)
                                if read_bytes > self.max_file_bytes or total_bytes > self.max_snapshot_bytes:
                                    return None
                                file_digest.update(chunk)
                        digest.update(file_digest.digest())
                    else:
                        return None
                except OSError:
                    return None
                if total_bytes > self.max_snapshot_bytes:
                    return None
        except (OSError, ValueError, RuntimeError):
            return None
        return digest.hexdigest()


class BayesianOutcomeModel:
    """Dirichlet-categorical model over previously observed tool outputs.

    A call is keyed by registered tool name and canonical JSON arguments. The
    caller-provided context fingerprint should include every mutable input
    relevant to that tool. When it changes, old outcomes for that call are
    evicted before predictions or observations are used. An explicit unknown
    category retains posterior probability mass for unobserved outcomes.

    ``persistence_path`` is opt-in because output strings and tool arguments
    can contain secrets. Persisted state uses restrictive file modes and atomic
    replacement; callers remain responsible for choosing a private path and
    retention policy. Cross-process persistence merges pending observation
    deltas under a private advisory lock and refreshes newer disk snapshots;
    it does not prove exchangeability/calibration of observations.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        context_fingerprint: ContextFingerprint,
        *,
        alpha: float = 1.0,
        canonicalize: Callable[[str], str] | None = None,
        persistence_path: str | Path | None = None,
        workspace_fingerprint: str | Callable[[], str | None] | None = None,
        max_state_bytes: int = 32 * 1024 * 1024,
        max_entries: int = 10000,
    ) -> None:
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if max_state_bytes < 1024 or max_entries < 1:
            raise ValueError("persistence limits are too small")
        self.context_fingerprint = context_fingerprint
        self.alpha = alpha
        self.canonicalize = canonicalize or (lambda output: output)
        self.persistence_path = Path(persistence_path).expanduser().resolve() if persistence_path else None
        self._workspace_fingerprint_provider = workspace_fingerprint
        self._workspace_scope_configured = workspace_fingerprint is not None
        self._workspace_scope = self._current_workspace_fingerprint()
        self._state_signature: tuple[int, int, int] | None = None
        self.max_state_bytes = max_state_bytes
        self.max_entries = max_entries
        self._active_context: dict[str, str] = {}
        self._counts: dict[tuple[str, str], Counter[str]] = {}
        self._pending_deltas: Counter[tuple[str, str, str]] = Counter()
        self._pending_invalidations: set[str] = set()
        self._thread_lock = threading.RLock()
        if self.persistence_path is not None:
            self._load_persisted()

    @staticmethod
    def _call_key(call: CallLike) -> str:
        try:
            payload = {"name": call.name, "arguments": call.arguments}
            return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (AttributeError, TypeError, ValueError) as exc:
            raise TypeError("call name and arguments must be JSON-serializable") from exc

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        assert self.persistence_path is not None
        path = self.persistence_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = path.with_suffix(path.suffix + ".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.fchmod(descriptor, 0o600)
        try:
            try:
                import fcntl
            except ImportError as exc:
                raise RuntimeError("persistent Bayesian state requires fcntl.flock support") from exc
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)

    def _current_workspace_fingerprint(self) -> str | None:
        provider = self._workspace_fingerprint_provider
        if provider is None:
            return None
        if isinstance(provider, str):
            return provider or None
        try:
            value = provider()
        except Exception:
            return None
        return value if isinstance(value, str) and value else None

    def _current_state_signature(self) -> tuple[int, int, int] | None:
        if self.persistence_path is None:
            return None
        try:
            metadata = self.persistence_path.stat()
        except FileNotFoundError:
            return None
        return metadata.st_mtime_ns, metadata.st_ino, metadata.st_size

    def _read_state_unlocked(
        self,
    ) -> tuple[dict[tuple[str, str], Counter[str]], str | None]:
        assert self.persistence_path is not None
        path = self.persistence_path
        if not path.exists():
            return {}, None
        metadata = path.stat()
        if stat.S_IMODE(metadata.st_mode) & 0o077:
            raise PermissionError("Bayesian state file must not be accessible by group or other users")
        if metadata.st_size > self.max_state_bytes:
            raise ValueError("Bayesian state file exceeds max_state_bytes")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Bayesian state file is unreadable or invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("Bayesian state root must be an object")
        if payload.get("schema_version") != self.SCHEMA_VERSION or payload.get("alpha") != self.alpha:
            raise ValueError("Bayesian state schema or alpha does not match this model")
        workspace_fingerprint = payload.get("workspace_fingerprint")
        if workspace_fingerprint is not None and (
            not isinstance(workspace_fingerprint, str) or not workspace_fingerprint
        ):
            raise ValueError("Bayesian state workspace_fingerprint is malformed")
        entries = payload.get("entries")
        if not isinstance(entries, list) or len(entries) > self.max_entries:
            raise ValueError("Bayesian state entry count is invalid")
        loaded: dict[tuple[str, str], Counter[str]] = {}
        seen_contexts: dict[str, str] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Bayesian state entry is malformed")
            call_key, context, outputs = entry.get("call_key"), entry.get("context"), entry.get("outputs")
            if not isinstance(call_key, str) or not isinstance(context, str) or not isinstance(outputs, dict):
                raise ValueError("Bayesian state entry fields are malformed")
            counts: Counter[str] = Counter()
            for output, count in outputs.items():
                if not isinstance(output, str) or type(count) is not int or count < 1:
                    raise ValueError("Bayesian state output count is malformed")
                counts[output] = count
            if counts:
                previous_context = seen_contexts.get(call_key)
                if previous_context is not None and previous_context != context:
                    raise ValueError("Bayesian state contains conflicting contexts for one call")
                key = (call_key, context)
                if key in loaded:
                    raise ValueError("Bayesian state contains duplicate entries")
                seen_contexts[call_key] = context
                loaded[key] = counts
        return loaded, workspace_fingerprint

    def _load_persisted(self) -> None:
        assert self.persistence_path is not None
        with self._thread_lock, self._file_lock():
            loaded, disk_workspace = self._read_state_unlocked()
            if (
                not (self._workspace_scope_configured and self._workspace_scope is None)
                and disk_workspace == self._workspace_scope
            ):
                self._counts = loaded
            else:
                self._counts = {}
            self._active_context = {call_key: context for call_key, context in self._counts}
            self._state_signature = self._current_state_signature()

    def _refresh_persisted_if_changed_locked(self) -> None:
        """Merge a newer disk snapshot with this process's still-unflushed deltas."""
        current_scope = self._current_workspace_fingerprint()
        if current_scope != self._workspace_scope:
            self._counts.clear()
            self._active_context.clear()
            self._pending_deltas.clear()
            self._pending_invalidations.clear()
            self._workspace_scope = current_scope
            self._state_signature = None
        if self.persistence_path is None:
            return
        if self._workspace_scope_configured and self._workspace_scope is None:
            # An unavailable workspace digest is a fail-closed state: do not
            # load or publish observations that cannot be isolated safely.
            self._counts.clear()
            self._active_context.clear()
            self._state_signature = self._current_state_signature()
            return
        signature = self._current_state_signature()
        if signature == self._state_signature:
            return
        with self._file_lock():
            loaded, disk_workspace = self._read_state_unlocked()
            if disk_workspace != self._workspace_scope:
                loaded = {}
            if self._pending_invalidations:
                loaded = {
                    key: value for key, value in loaded.items()
                    if key[0] not in self._pending_invalidations
                }
            for (call_key, context, output), increment in self._pending_deltas.items():
                loaded.setdefault((call_key, context), Counter())[output] += increment
            self._counts = loaded
            self._active_context = {call_key: context for call_key, context in loaded}
            self._state_signature = self._current_state_signature()

    def _persist(self) -> None:
        if self.persistence_path is None:
            return
        with self._thread_lock:
            self._refresh_persisted_if_changed_locked()
            if self._workspace_scope_configured and self._workspace_scope is None:
                return
            path = self.persistence_path
            with self._file_lock():
                disk_counts, disk_workspace = self._read_state_unlocked()
                merged = disk_counts if disk_workspace == self._workspace_scope else {}
                if self._pending_invalidations:
                    merged = {
                        key: value for key, value in merged.items()
                        if key[0] not in self._pending_invalidations
                    }
                for (call_key, context, output), increment in self._pending_deltas.items():
                    merged.setdefault((call_key, context), Counter())[output] += increment
                contexts: dict[str, str] = {}
                for call_key, context in merged:
                    previous = contexts.get(call_key)
                    if previous is not None and previous != context:
                        raise ValueError("concurrent persisted states disagree on workspace context")
                    contexts[call_key] = context
                if len(merged) > self.max_entries:
                    keep = sorted(merged)[-self.max_entries:]
                    merged = {key: merged[key] for key in keep}
                entries = [
                    {
                        "call_key": call_key,
                        "context": context,
                        "outputs": dict(sorted(counts.items())),
                    }
                    for (call_key, context), counts in sorted(merged.items())
                ]
                payload = json.dumps(
                    {
                        "schema_version": self.SCHEMA_VERSION,
                        "alpha": self.alpha,
                        "workspace_fingerprint": self._workspace_scope,
                        "entries": entries,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
                if len(payload) > self.max_state_bytes:
                    raise ValueError("updated Bayesian state exceeds max_state_bytes")
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
                )
                try:
                    os.fchmod(descriptor, 0o600)
                    with os.fdopen(descriptor, "wb") as destination:
                        destination.write(payload)
                        destination.flush()
                        os.fsync(destination.fileno())
                    os.replace(temporary_name, path)
                    directory_fd = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
                finally:
                    if os.path.exists(temporary_name):
                        os.unlink(temporary_name)
                self._counts = merged
                self._active_context = {call_key: context for call_key, context in merged}
                self._pending_deltas.clear()
                self._pending_invalidations.clear()
                self._state_signature = self._current_state_signature()

    def _key(self, call: CallLike) -> tuple[str, str] | None:
        with self._thread_lock:
            self._refresh_persisted_if_changed_locked()
        call_key = self._call_key(call)
        context = self.context_fingerprint(call)
        if not isinstance(context, str) or not context:
            return None
        previous = self._active_context.get(call_key)
        if previous is not None and previous != context:
            self._counts.pop((call_key, previous), None)
            self._pending_invalidations.add(call_key)
        self._active_context[call_key] = context
        return call_key, context

    def observe(self, call: CallLike, output: str) -> None:
        """Update counts only when the current environment fingerprint is safe."""
        if not isinstance(output, str):
            raise TypeError("observed output must be a string")
        key = self._key(call)
        if key is None:
            return
        canonical = self.canonicalize(output)
        if not isinstance(canonical, str):
            raise TypeError("canonicalize must return a string")
        with self._thread_lock:
            self._counts.setdefault(key, Counter())[canonical] += 1
            self._pending_deltas[(key[0], key[1], canonical)] += 1
        self._persist()

    def posterior_outcomes(self, call: CallLike, top_k: int = 1) -> list[OutcomePrediction]:
        """Synchronously expose posterior support; empty means abstain."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        key = self._key(call)
        if key is None:
            return []
        if self._pending_invalidations:
            self._persist()
        counts = self._counts.get(key)
        if not counts:
            return []
        total = sum(counts.values())
        denominator = total + self.alpha * (len(counts) + 1)
        ranked = sorted(
            counts.items(), key=lambda item: (-(item[1] + self.alpha) / denominator, item[0])
        )
        return [
            OutcomePrediction(
                output,
                (count + self.alpha) / denominator,
                posterior_variance=(count + self.alpha)
                * (denominator - (count + self.alpha))
                / (denominator**2 * (denominator + 1)),
                posterior_concentration=denominator,
            )
            for output, count in ranked[:top_k]
        ]

    async def predict_outcomes(
        self, call: CallLike, _history: list[dict[str, Any]], top_k: int = 1
    ) -> list[OutcomePrediction]:
        # _key() may refresh a Git workspace scope and read persisted state.
        return await asyncio.to_thread(self.posterior_outcomes, call, top_k)

    async def __call__(self, call: CallLike, history: list[dict[str, Any]]) -> str:
        outcomes = await self.predict_outcomes(call, history, top_k=1)
        if not outcomes:
            raise LookupError("Bayesian outcome model has no safe prediction for this call")
        return outcomes[0].output

    def clear(self) -> None:
        """Discard all in-memory and persisted observations."""
        call_keys = set(self._active_context)
        self._counts.clear()
        self._active_context.clear()
        self._pending_deltas.clear()
        self._pending_invalidations.update(call_keys)
        if self.persistence_path is not None:
            self._persist()
