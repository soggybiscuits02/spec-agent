"""Workspace integrity checks and disposable workspace-copy tool sandboxes.

These utilities improve isolation but are not an OS security boundary: commands
still run as the caller's user and can access network, home-directory files,
and other processes unless separately sandboxed by the host.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from collections.abc import Callable
from typing import Any, Mapping, Sequence, TYPE_CHECKING

from spec_agent.core.engine import ToolCall

if TYPE_CHECKING:
    from spec_agent.tools.subprocess import CommandBuilder
else:
    CommandBuilder = Callable[[dict[str, Any]], Sequence[str]]


DEFAULT_EPHEMERAL_PATHS = (
    ".pytest_cache/**",
    "__pycache__/**",
    "**/__pycache__/**",
    ".mypy_cache/**",
    ".ruff_cache/**",
    ".spec_agent_cache/**",
    "coverage/**",
    "htmlcov/**",
    "build/**",
    "dist/**",
    ".venv/**",
)


class WorkspaceIntegrityError(RuntimeError):
    """Raised when workspace state cannot be safely fingerprinted."""


class ReadOnlyViolationError(RuntimeError):
    """A tool declared read-only changed Git-visible workspace state."""


def _is_ignored(relative: str, patterns: Sequence[str]) -> bool:
    path = PurePosixPath(relative)
    for pattern in patterns:
        if fnmatch.fnmatchcase(relative, pattern):
            return True
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if relative == prefix or relative.startswith(prefix + "/"):
                return True
    return False


def _hash_file(path: Path, *, max_file_bytes: int) -> bytes:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            total += len(chunk)
            if total > max_file_bytes:
                raise WorkspaceIntegrityError(f"workspace file exceeds size limit: {path}")
            digest.update(chunk)
    return digest.digest()


class WorkspaceIntegrityGuard:
    """Hash tracked and non-ignored untracked files before/after a read-only tool.

    The digest includes staged Git diffs, regular-file contents, executable
    modes, and symlink targets. Configurable ephemeral paths (cache/build
    outputs by default) are excluded. Git state or oversized/unreadable files
    fail closed; ignored files and environmental inputs remain outside scope.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        ignore_paths: Sequence[str] = DEFAULT_EPHEMERAL_PATHS,
        timeout_seconds: float = 5.0,
        max_file_bytes: int = 128 * 1024 * 1024,
        max_snapshot_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if timeout_seconds <= 0 or max_file_bytes < 1 or max_snapshot_bytes < 1:
            raise ValueError("workspace guard limits must be positive")
        self.root = Path(root).resolve()
        self.ignore_paths = tuple(ignore_paths)
        self.timeout_seconds = timeout_seconds
        self.max_file_bytes = max_file_bytes
        self.max_snapshot_bytes = max_snapshot_bytes

    def fingerprint(self) -> str:
        digest = hashlib.sha256(b"spec-agent-workspace-guard-v1\0")
        try:
            paths = subprocess.run(
                ["git", "-C", str(self.root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
            ).stdout
            staged = subprocess.run(
                ["git", "-C", str(self.root), "diff", "--cached", "--binary", "--"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkspaceIntegrityError(f"could not inspect Git workspace: {exc}") from exc
        if len(paths) + len(staged) > self.max_snapshot_bytes:
            raise WorkspaceIntegrityError("Git metadata exceeds workspace snapshot size limit")
        digest.update(hashlib.sha256(staged).digest())
        total_bytes = len(paths) + len(staged)
        for raw in sorted(set(paths.split(b"\0"))):
            if not raw:
                continue
            relative = os.fsdecode(raw).replace(os.sep, "/")
            if _is_ignored(relative, self.ignore_paths):
                continue
            path = self.root / os.fsdecode(raw)
            relative_bytes = relative.encode("utf-8", errors="surrogateescape") + b"\0"
            total_bytes += len(relative_bytes)
            digest.update(relative_bytes)
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                digest.update(b"missing\0")
                continue
            except OSError as exc:
                raise WorkspaceIntegrityError(f"could not inspect {relative!r}: {exc}") from exc
            digest.update(str(stat.S_IMODE(metadata.st_mode)).encode() + b"\0")
            if stat.S_ISLNK(metadata.st_mode):
                link = os.fsencode(os.readlink(path))
                total_bytes += len(link)
                digest.update(link)
            elif stat.S_ISREG(metadata.st_mode):
                total_bytes += metadata.st_size
                if total_bytes > self.max_snapshot_bytes:
                    raise WorkspaceIntegrityError("workspace exceeds snapshot size limit")
                digest.update(_hash_file(path, max_file_bytes=self.max_file_bytes))
            else:
                raise WorkspaceIntegrityError(f"unsupported workspace entry type: {relative!r}")
            if total_bytes > self.max_snapshot_bytes:
                raise WorkspaceIntegrityError("workspace exceeds snapshot size limit")
        return digest.hexdigest()

    def verify_unchanged(self, before: str) -> None:
        after = self.fingerprint()
        if after != before:
            raise ReadOnlyViolationError(
                f"read-only tool changed Git-visible workspace state under {self.root}"
            )


class WorkspaceSandbox:
    """Disposable workspace copy; changes are discarded unless ``publish`` runs.

    ``publish`` synchronizes sandbox file changes back to the source only after
    confirming the source still matches its entry snapshot. It uses per-file
    atomic replacement and best-effort rollback if a write fails, but a
    multi-file publish is not globally atomic against crashes or concurrent
    writers. The copy excludes ``.git`` and configured ephemeral paths.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        ignore_paths: Sequence[str] = DEFAULT_EPHEMERAL_PATHS,
        max_file_bytes: int = 128 * 1024 * 1024,
        max_snapshot_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if max_file_bytes < 1 or max_snapshot_bytes < 1:
            raise ValueError("sandbox size limits must be positive")
        self.root = Path(root).resolve()
        self.ignore_paths = tuple(ignore_paths) + (".git", ".git/**")
        self.max_file_bytes = max_file_bytes
        self.max_snapshot_bytes = max_snapshot_bytes
        self.path: Path | None = None
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._baseline: dict[str, tuple[str, bytes | str, int]] = {}

    def __enter__(self) -> "WorkspaceSandbox":
        if not self.root.is_dir():
            raise ValueError("workspace root must be an existing directory")
        self._baseline = self._snapshot(self.root)
        self._temporary = tempfile.TemporaryDirectory(prefix="spec-agent-workspace-")
        self.path = Path(self._temporary.name) / "workspace"
        try:
            self.path.mkdir()
            self._copy_into(self.root, self.path)
            if self._snapshot(self.path) != self._baseline:
                raise WorkspaceIntegrityError("workspace changed while sandbox snapshot was created")
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
            self.path = None

    def publish(self) -> None:
        """Apply sandbox changes to the original workspace explicitly."""
        if self.path is None:
            raise RuntimeError("sandbox is not active")
        if self._snapshot(self.root) != self._baseline:
            raise WorkspaceIntegrityError("source workspace changed since sandbox creation; refusing publish")
        candidate = self._snapshot(self.path)
        changed = sorted(path for path in self._baseline.keys() | candidate.keys()
                         if self._baseline.get(path) != candidate.get(path))
        backup_root = Path(tempfile.mkdtemp(prefix="spec-agent-publish-backup-", dir=self.root.parent))
        applied: list[str] = []
        try:
            for relative in changed:
                source = self.root / relative
                backup = backup_root / relative
                if source.exists() or source.is_symlink():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_symlink():
                        os.symlink(os.readlink(source), backup)
                    elif source.is_file():
                        shutil.copy2(source, backup)
                applied.append(relative)
                replacement = self.path / relative
                if relative not in candidate:
                    if source.is_dir() and not source.is_symlink():
                        shutil.rmtree(source)
                    else:
                        source.unlink(missing_ok=True)
                    continue
                parent = source.parent
                while parent != self.root and self.root in parent.parents:
                    if parent.is_symlink():
                        raise WorkspaceIntegrityError(f"refusing to publish through symlink parent: {relative!r}")
                    parent = parent.parent
                if replacement.is_file() and source.is_dir() and not source.is_symlink():
                    raise WorkspaceIntegrityError(f"file/directory type replacement is not supported: {relative!r}")
                source.parent.mkdir(parents=True, exist_ok=True)
                if replacement.is_symlink():
                    link_target = os.readlink(replacement)
                    if os.path.isabs(link_target) or not (source.parent / link_target).resolve().is_relative_to(self.root):
                        raise WorkspaceIntegrityError(f"refusing to publish unsafe symlink: {relative!r}")
                    temporary = source.with_name(source.name + ".spec-agent-tmp-link")
                    temporary.unlink(missing_ok=True)
                    os.symlink(link_target, temporary)
                    os.replace(temporary, source)
                else:
                    temporary = source.with_name(source.name + ".spec-agent-tmp")
                    shutil.copy2(replacement, temporary)
                    os.replace(temporary, source)
        except Exception:
            for relative in reversed(applied):
                source = self.root / relative
                backup = backup_root / relative
                try:
                    if backup.is_symlink():
                        source.unlink(missing_ok=True)
                        os.symlink(os.readlink(backup), source)
                    elif backup.is_file():
                        temporary = source.with_name(source.name + ".spec-agent-restore-tmp")
                        shutil.copy2(backup, temporary)
                        os.replace(temporary, source)
                    elif source.exists() and source.is_file():
                        source.unlink()
                except OSError:
                    pass
            raise
        finally:
            shutil.rmtree(backup_root, ignore_errors=True)
        self._baseline = self._snapshot(self.root)

    def _snapshot(self, root: Path) -> dict[str, tuple[str, bytes | str, int]]:
        result: dict[str, tuple[str, bytes | str, int]] = {}
        total_bytes = 0
        for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
            current_path = Path(current)
            symlink_dirs = [name for name in dirs if (current_path / name).is_symlink()]
            dirs[:] = [
                name for name in dirs
                if name not in symlink_dirs
                and not _is_ignored((current_path / name).relative_to(root).as_posix(), self.ignore_paths)
            ]
            files = list(files) + symlink_dirs
            for name in files:
                path = current_path / name
                relative = path.relative_to(root).as_posix()
                if _is_ignored(relative, self.ignore_paths):
                    continue
                try:
                    metadata = path.lstat()
                    mode = stat.S_IMODE(metadata.st_mode)
                    total_bytes += len(os.fsencode(relative))
                    if stat.S_ISLNK(metadata.st_mode):
                        target = os.readlink(path)
                        total_bytes += len(os.fsencode(target))
                        result[relative] = ("symlink", target, mode)
                    elif stat.S_ISREG(metadata.st_mode):
                        total_bytes += metadata.st_size
                        result[relative] = ("file", _hash_file(path, max_file_bytes=self.max_file_bytes), mode)
                    else:
                        raise WorkspaceIntegrityError(f"unsupported workspace entry type: {relative!r}")
                    if total_bytes > self.max_snapshot_bytes:
                        raise WorkspaceIntegrityError("workspace exceeds sandbox snapshot size limit")
                except OSError as exc:
                    raise WorkspaceIntegrityError(f"could not snapshot {relative!r}: {exc}") from exc
        return result

    def _copy_into(self, source: Path, destination: Path) -> None:
        for entry in source.iterdir():
            relative = entry.relative_to(source).as_posix()
            if _is_ignored(relative, self.ignore_paths):
                continue
            target = destination / entry.name
            if entry.is_symlink():
                link_target = os.readlink(entry)
                resolved_target = entry.resolve(strict=False)
                if os.path.isabs(link_target) or not resolved_target.is_relative_to(self.root):
                    raise WorkspaceIntegrityError(f"refusing to copy unsafe symlink: {relative!r}")
                os.symlink(link_target, target)
            elif entry.is_dir():
                target.mkdir()
                self._copy_into(entry, target)
            elif entry.is_file():
                shutil.copy2(entry, target)
            else:
                raise WorkspaceIntegrityError(f"unsupported workspace entry type: {relative!r}")


class IsolatedToolRunner:
    """Run registered commands in disposable workspace copies.

    By default mutating-tool calls run in disposable workspace copies and are
    discarded. ``read_only_tools`` take a zero-copy path against the source and
    receive before/after Git-visible integrity checks. Set
    ``use_disposable_workspace=False`` only when direct execution is intended;
    names listed in ``publish_on_success`` explicitly synchronize successful
    sandbox changes and this file sync is not a Git commit.
    """

    def __init__(
        self,
        command_builders: Mapping[str, CommandBuilder],
        *,
        cwd: str | Path,
        publish_on_success: Sequence[str] = (),
        read_only_tools: Sequence[str] = (),
        early_dispatch_safe_tools: Sequence[str] = (),
        use_disposable_workspace: bool = True,
        timeout_seconds: float = 30.0,
        max_output_bytes: int = 1_000_000,
        max_file_bytes: int = 128 * 1024 * 1024,
        max_snapshot_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.root = Path(cwd).resolve()
        self.command_builders = dict(command_builders)
        self.publish_on_success = frozenset(publish_on_success)
        self.read_only_tools = frozenset(read_only_tools)
        unknown = self.publish_on_success - self.command_builders.keys()
        unknown_read_only = self.read_only_tools - self.command_builders.keys()
        if unknown:
            raise ValueError(f"publish_on_success includes unknown tools: {sorted(unknown)}")
        if unknown_read_only or self.read_only_tools & self.publish_on_success:
            raise ValueError("read-only tools must be registered and cannot publish changes")
        self.use_disposable_workspace = bool(use_disposable_workspace)
        requested_early = frozenset(early_dispatch_safe_tools)
        self.early_dispatch_safe_tools = requested_early | self.read_only_tools
        unknown_early = self.early_dispatch_safe_tools - self.command_builders.keys()
        if unknown_early or self.early_dispatch_safe_tools & self.publish_on_success:
            raise ValueError("early-dispatch tools must be registered and cannot publish workspace changes")
        if not self.use_disposable_workspace and self.early_dispatch_safe_tools - self.read_only_tools:
            raise ValueError(
                "early-dispatch tools must be read-only when disposable workspaces are disabled"
            )
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.max_file_bytes = max_file_bytes
        self.max_snapshot_bytes = max_snapshot_bytes

    async def __call__(self, tool_call: ToolCall) -> str:
        if tool_call.name not in self.command_builders:
            raise ValueError(f"unregistered tool: {tool_call.name}")
        from spec_agent.tools.subprocess import SubprocessTool

        if tool_call.name in self.read_only_tools or not self.use_disposable_workspace:
            # Declared read-only calls avoid repository copying, but are still
            # post-checked by SubprocessTool's Git-visible integrity digest.
            runner = SubprocessTool(
                {tool_call.name: self.command_builders[tool_call.name]},
                cwd=self.root,
                timeout_seconds=self.timeout_seconds,
                max_output_bytes=self.max_output_bytes,
                read_only_tools=(
                    (tool_call.name,) if tool_call.name in self.read_only_tools else ()
                ),
            )
            return await runner(tool_call)

        with WorkspaceSandbox(
            self.root,
            max_file_bytes=self.max_file_bytes,
            max_snapshot_bytes=self.max_snapshot_bytes,
        ) as sandbox:
            runner = SubprocessTool(
                {tool_call.name: self.command_builders[tool_call.name]},
                cwd=sandbox.path,
                timeout_seconds=self.timeout_seconds,
                max_output_bytes=self.max_output_bytes,
            )
            output = await runner(tool_call)
            if tool_call.name in self.publish_on_success and output.startswith("exit_code: 0\n"):
                sandbox.publish()
            return output
