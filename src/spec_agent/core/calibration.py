"""Online probabilistic-forecast diagnostics and conservative fallback."""

from __future__ import annotations

import json
import math
import os
import stat
import tempfile
import threading
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

from .prediction import OutcomePrediction


@dataclass(frozen=True)
class _CalibrationRecord:
    brier: float
    surprise_nats: float
    zero_probability: bool
    lower_bound: float | None
    hit: bool | None


class CalibrationAuditor:
    """Track proper scores and a descriptive lower-bound coverage diagnostic.

    Forecasts include an implicit residual ``unknown`` category for probability
    mass not enumerated by the predictor. The per-tool sliding-window fallback
    compares a Wilson lower bound on realized hit frequency with the mean
    supplied Cantelli bound; this is a conservative operational trigger, not a
    sequentially-valid hypothesis test or proof of distribution shift.
    """

    def __init__(
        self,
        *,
        window_size: int = 100,
        minimum_window_samples: int = 20,
        wilson_z: float = 1.96,
        fallback_margin: float = 0.0,
        surprise_epsilon: float = 1e-12,
        persistence_path: str | Path | None = None,
        workspace_fingerprint: Callable[[], str | None] | None = None,
        max_state_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        if window_size < 1 or minimum_window_samples < 1:
            raise ValueError("calibration window sizes must be positive")
        if not math.isfinite(wilson_z) or wilson_z <= 0:
            raise ValueError("wilson_z must be finite and positive")
        if not math.isfinite(fallback_margin) or fallback_margin < 0:
            raise ValueError("fallback_margin must be finite and non-negative")
        if not math.isfinite(surprise_epsilon) or not 0 < surprise_epsilon < 1:
            raise ValueError("surprise_epsilon must be between zero and one")
        if max_state_bytes < 1024:
            raise ValueError("max_state_bytes is too small")
        if persistence_path is not None and workspace_fingerprint is None:
            raise ValueError("persisted calibration requires a workspace_fingerprint callback")
        self.window_size = window_size
        self.minimum_window_samples = minimum_window_samples
        self.wilson_z = wilson_z
        self.fallback_margin = fallback_margin
        self.surprise_epsilon = surprise_epsilon
        self._records: dict[tuple[str, str], deque[_CalibrationRecord]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._abstain: set[tuple[str, str]] = set()
        self.persistence_path = (
            Path(persistence_path).expanduser().resolve() if persistence_path is not None else None
        )
        self.workspace_fingerprint = workspace_fingerprint
        self.max_state_bytes = max_state_bytes
        self._workspace_digest: str | None = None
        self.persistence_error: str | None = None
        self._thread_lock = threading.RLock()
        if self.persistence_path is not None:
            self._refresh_workspace_context(force=True)

    def observe(
        self,
        tool_name: str,
        predictions: Sequence[OutcomePrediction],
        actual_output: str,
        *,
        selected_lower_bound: float | None = None,
        selected_hit: bool | None = None,
        context_key: str = "default",
    ) -> None:
        """Record one realized multiclass forecast and optional selected-set hit."""
        self._refresh_workspace_context()
        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(actual_output, str):
            raise TypeError("actual_output must be a string")
        if not isinstance(context_key, str) or not context_key:
            raise ValueError("context_key must be a non-empty string")
        if selected_lower_bound is not None:
            if not math.isfinite(selected_lower_bound) or not 0 <= selected_lower_bound <= 1:
                raise ValueError("selected_lower_bound must be finite and in [0, 1]")
            if selected_hit is None:
                raise ValueError("selected_hit is required when recording a lower bound")
        elif selected_hit is not None:
            raise ValueError("selected_lower_bound is required when recording selected_hit")

        mass = 0.0
        probabilities: dict[str, float] = {}
        for outcome in predictions:
            if not isinstance(outcome, OutcomePrediction):
                raise TypeError("predictions must contain OutcomePrediction values")
            probability = outcome.probability
            if type(probability) not in (int, float) or not math.isfinite(probability):
                raise ValueError("forecast probabilities must be finite real numbers")
            if not 0 <= probability <= 1:
                raise ValueError("forecast probabilities must be in [0, 1]")
            if outcome.output in probabilities:
                raise ValueError("forecast outcome strings must be unique")
            probabilities[outcome.output] = float(probability)
            mass += float(probability)
        if mass > 1 + 1e-9:
            raise ValueError("forecast probabilities must sum to at most one")

        residual = max(0.0, 1.0 - mass)
        actual_probability = probabilities.get(actual_output, residual)
        score = sum(
            (probability - float(output == actual_output)) ** 2
            for output, probability in probabilities.items()
        )
        score += (residual - float(actual_output not in probabilities)) ** 2
        record = _CalibrationRecord(
            brier=score,
            surprise_nats=-math.log(max(actual_probability, self.surprise_epsilon)),
            zero_probability=(actual_probability == 0.0),
            lower_bound=selected_lower_bound,
            hit=selected_hit,
        )
        key = (tool_name, context_key)
        records = self._records[key]
        records.append(record)
        self._update_fallback(key, records)
        self._persist_record(key, record)

    def _update_fallback(
        self, key: tuple[str, str], records: deque[_CalibrationRecord]
    ) -> None:
        bounded = [record for record in records if record.lower_bound is not None]
        if key in self._abstain or len(bounded) < self.minimum_window_samples:
            return
        successes = sum(bool(record.hit) for record in bounded)
        count = len(bounded)
        empirical_wilson_lcb = self._wilson_lower(successes, count, self.wilson_z)
        mean_predicted_lcb = math.fsum(record.lower_bound or 0.0 for record in bounded) / count
        if empirical_wilson_lcb + self.fallback_margin < mean_predicted_lcb:
            self._abstain.add(key)

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        assert self.persistence_path is not None
        path = self.persistence_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = path.with_suffix(path.suffix + ".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.fchmod(descriptor, 0o600)
        try:
            try:
                import fcntl
            except ImportError:
                with self._thread_lock:
                    yield
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)

    def _refresh_workspace_context(self, *, force: bool = False) -> None:
        if self.persistence_path is None or self.workspace_fingerprint is None:
            return
        try:
            digest = self.workspace_fingerprint()
        except Exception:
            digest = None
        if not isinstance(digest, str) or not digest:
            digest = None
        if not force and digest == self._workspace_digest:
            return
        self._workspace_digest = digest
        self._records.clear()
        self._abstain.clear()
        if digest is None:
            return
        with self._state_lock():
            self._records, self._abstain = self._read_state_unlocked(digest)

    def _read_state_unlocked(
        self, digest: str
    ) -> tuple[dict[tuple[str, str], deque[_CalibrationRecord]], set[tuple[str, str]]]:
        assert self.persistence_path is not None
        path = self.persistence_path
        records: dict[tuple[str, str], deque[_CalibrationRecord]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        abstain: set[tuple[str, str]] = set()
        if not path.exists():
            return records, abstain
        metadata = path.stat()
        if stat.S_IMODE(metadata.st_mode) & 0o077:
            raise PermissionError("calibration state file must be private")
        if metadata.st_size > self.max_state_bytes:
            raise ValueError("calibration state file exceeds max_state_bytes")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("calibration state file is unreadable or invalid JSON") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("calibration state schema is invalid")
        if payload.get("workspace_digest") != digest:
            return records, abstain
        if (
            payload.get("window_size") != self.window_size
            or payload.get("minimum_window_samples") != self.minimum_window_samples
            or payload.get("wilson_z") != self.wilson_z
            or payload.get("fallback_margin") != self.fallback_margin
            or payload.get("surprise_epsilon") != self.surprise_epsilon
        ):
            raise ValueError("calibration state policy does not match")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ValueError("calibration state entries are malformed")
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("calibration state entry is malformed")
            tool, context = item.get("tool"), item.get("context")
            brier, surprise = item.get("brier"), item.get("surprise_nats")
            zero, lower, hit = (
                item.get("zero_probability"), item.get("lower_bound"), item.get("hit")
            )
            if not isinstance(tool, str) or not tool or not isinstance(context, str) or not context:
                raise ValueError("calibration state key is malformed")
            if (
                type(brier) not in (int, float) or not math.isfinite(brier) or not 0 <= brier <= 2
                or type(surprise) not in (int, float) or not math.isfinite(surprise) or surprise < 0
                or type(zero) is not bool
            ):
                raise ValueError("calibration state score is malformed")
            if lower is not None and (
                type(lower) not in (int, float) or not math.isfinite(lower) or not 0 <= lower <= 1
            ):
                raise ValueError("calibration state lower bound is malformed")
            if lower is None and hit is not None or lower is not None and type(hit) is not bool:
                raise ValueError("calibration state hit flag is malformed")
            records[(tool, context)].append(
                _CalibrationRecord(float(brier), float(surprise), zero, lower, hit)
            )
        raw_abstain = payload.get("abstain", [])
        if not isinstance(raw_abstain, list):
            raise ValueError("calibration state abstain set is malformed")
        for item in raw_abstain:
            if not isinstance(item, list) or len(item) != 2 or not all(isinstance(x, str) and x for x in item):
                raise ValueError("calibration abstain entry is malformed")
            abstain.add((item[0], item[1]))
        return records, abstain

    def _persist_record(
        self, key: tuple[str, str], record: _CalibrationRecord
    ) -> None:
        if self.persistence_path is None or self._workspace_digest is None:
            return
        try:
            with self._state_lock():
                records, abstain = self._read_state_unlocked(self._workspace_digest)
                rows = records[key]
                rows.append(record)
                for current_key, current_rows in records.items():
                    bounded = [row for row in current_rows if row.lower_bound is not None]
                    if len(bounded) >= self.minimum_window_samples:
                        hits = sum(bool(row.hit) for row in bounded)
                        mean_bound = math.fsum(row.lower_bound or 0.0 for row in bounded) / len(bounded)
                        wilson = self._wilson_lower(hits, len(bounded), self.wilson_z)
                        if wilson + self.fallback_margin < mean_bound:
                            abstain.add(current_key)
                entries = [
                    {
                        "tool": tool,
                        "context": context,
                        "brier": row.brier,
                        "surprise_nats": row.surprise_nats,
                        "zero_probability": row.zero_probability,
                        "lower_bound": row.lower_bound,
                        "hit": row.hit,
                    }
                    for (tool, context), rows in sorted(records.items())
                    for row in rows
                ]
                payload = json.dumps(
                    {
                        "schema_version": 1,
                        "window_size": self.window_size,
                        "minimum_window_samples": self.minimum_window_samples,
                        "wilson_z": self.wilson_z,
                        "fallback_margin": self.fallback_margin,
                        "surprise_epsilon": self.surprise_epsilon,
                        "workspace_digest": self._workspace_digest,
                        "entries": entries,
                        "abstain": [list(item) for item in sorted(abstain)],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                if len(payload) > self.max_state_bytes:
                    raise ValueError("updated calibration state exceeds max_state_bytes")
                path = self.persistence_path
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
                self._records, self._abstain = records, abstain
        except Exception as exc:
            self.persistence_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _wilson_lower(successes: int, count: int, z: float) -> float:
        if count < 1:
            return 0.0
        rate = successes / count
        z2 = z * z
        denominator = 1 + z2 / count
        center = rate + z2 / (2 * count)
        radius = z * math.sqrt(rate * (1 - rate) / count + z2 / (4 * count * count))
        return max(0.0, (center - radius) / denominator)

    def should_abstain(self, tool_name: str, *, context_key: str = "default") -> bool:
        """Whether this tool/context triggered fail-closed routing."""
        self._refresh_workspace_context()
        return (tool_name, context_key) in self._abstain

    def metrics(
        self, tool_name: str | None = None, *, context_key: str | None = None
    ) -> dict[str, float | int | bool | str | None]:
        """Return JSON-serializable rolling metrics for one tool/context or all."""
        self._refresh_workspace_context()
        if tool_name is None:
            records = [record for rows in self._records.values() for record in rows]
        elif context_key is not None:
            records = list(self._records.get((tool_name, context_key), ()))
        else:
            records = [
                record
                for (name, _context), rows in self._records.items()
                if name == tool_name
                for record in rows
            ]
        bounded = [record for record in records if record.lower_bound is not None]
        hits = sum(bool(record.hit) for record in bounded)
        count = len(bounded)
        mean_lcb = (
            math.fsum(record.lower_bound or 0.0 for record in bounded) / count
            if count else None
        )
        empirical_rate = hits / count if count else None
        return {
            "samples": len(records),
            "mean_brier_score": (
                math.fsum(record.brier for record in records) / len(records) if records else None
            ),
            "mean_surprise_nats": (
                math.fsum(record.surprise_nats for record in records) / len(records)
                if records else None
            ),
            "zero_probability_outcomes": sum(record.zero_probability for record in records),
            "cantelli_bound_samples": count,
            "mean_selected_lower_bound": mean_lcb,
            "empirical_selected_hit_rate": empirical_rate,
            "wilson_hit_rate_lower_bound": (
                self._wilson_lower(hits, count, self.wilson_z) if count else None
            ),
            "empirical_lower_bound_deficit": (
                max(0.0, mean_lcb - empirical_rate)
                if mean_lcb is not None and empirical_rate is not None else None
            ),
            "persistence_error": self.persistence_error,
            "fallback_abstain": (
                self.should_abstain(tool_name, context_key=context_key)
                if tool_name is not None and context_key is not None
                else any(name == tool_name for name, _context in self._abstain)
                if tool_name is not None
                else bool(self._abstain)
            ),
        }
