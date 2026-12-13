"""Cost-aware online routing between sequential and speculative steps."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Mapping


@dataclass
class ToolProfile:
    """Recent per-tool measurements used by the adaptive router."""

    latencies_ms: list[float] = field(default_factory=list)
    hits: int = 0
    total: int = 0
    prediction_ms: list[float] = field(default_factory=list)
    continuation_ms: list[float] = field(default_factory=list)
    rollback_ms: list[float] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        # Conservative neutral prior until the first speculative observation.
        return self.hits / self.total if self.total else 0.5

    @staticmethod
    def _record_recent(values: list[float], sample: float) -> None:
        values.append(sample)
        if len(values) > 20:
            del values[:-20]

    @staticmethod
    def _recent_mean(values: list[float], fallback: float) -> float:
        return statistics.fmean(values) if values else fallback


@dataclass(frozen=True)
class GateDecision:
    tool_name: str
    should_speculate: bool
    expected_saving_ms: float
    estimated_tool_ms: float
    estimated_prediction_ms: float
    estimated_continuation_ms: float
    estimated_hit_rate: float
    reason: str


class AdaptiveSpeculationGate:
    """Choose STE only when its estimated expected latency beats sequential.

    For a tool with estimated environment latency ``E``, prediction latency
    ``S``, continuation latency ``R``, hit probability ``p``, verifier plus
    scheduling overhead ``O``, and extra miss rollback work ``B`` (the
    corrective continuation and any provider restore cost), the simplified
    estimates are:

        T_seq  = E + R
        T_hit  = max(E, S + R) + O
        T_miss = T_hit + B
        saving = T_seq - (p*T_hit + (1-p)*T_miss)

    The gate requires positive estimated saving and a minimum hit rate. These
    are online point estimates, not a statistical guarantee; production use
    should add confidence bounds and trace-specific calibration.
    """

    DEFAULT_FAST_TOOLS = frozenset({
        "pwd", "git_branch", "echo", "ls", "git_status", "git_head", "read_readme", "source_files",
    })

    def __init__(
        self,
        *,
        default_tool_latency_ms: float = 500.0,
        prediction_latency_ms: float = 25.0,
        continuation_latency_ms: float = 450.0,
        rollback_latency_ms: float = 450.0,
        scheduling_overhead_ms: float = 1.0,
        verification_overhead_ms: float = 1.0,
        min_hit_rate: float = 0.25,
        min_expected_saving_ms: float = 0.0,
        expected_tool_latencies_ms: Mapping[str, float] | None = None,
        known_fast_tools: frozenset[str] | set[str] | None = None,
    ) -> None:
        values = (
            default_tool_latency_ms,
            prediction_latency_ms,
            continuation_latency_ms,
            rollback_latency_ms,
            scheduling_overhead_ms,
            verification_overhead_ms,
            min_expected_saving_ms,
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("latency and saving estimates must be finite and non-negative")
        if not 0 <= min_hit_rate <= 1:
            raise ValueError("min_hit_rate must be between 0 and 1")
        self.default_tool_latency_ms = default_tool_latency_ms
        self.default_prediction_latency_ms = prediction_latency_ms
        self.default_continuation_latency_ms = continuation_latency_ms
        self.default_rollback_latency_ms = rollback_latency_ms
        self.scheduling_overhead_ms = scheduling_overhead_ms
        self.verification_overhead_ms = verification_overhead_ms
        self.min_hit_rate = min_hit_rate
        self.min_expected_saving_ms = min_expected_saving_ms
        self.expected_tool_latencies_ms = dict(expected_tool_latencies_ms or {})
        if any(not math.isfinite(value) or value < 0 for value in self.expected_tool_latencies_ms.values()):
            raise ValueError("per-tool latency estimates must be finite and non-negative")
        self.known_fast_tools = frozenset(
            self.DEFAULT_FAST_TOOLS if known_fast_tools is None else known_fast_tools
        )
        self.profiles: dict[str, ToolProfile] = {}

    def profile(self, tool_name: str) -> ToolProfile:
        return self.profiles.setdefault(tool_name, ToolProfile())

    def evaluate(self, tool_name: str) -> GateDecision:
        profile = self.profile(tool_name)
        estimated_tool = ToolProfile._recent_mean(
            profile.latencies_ms,
            self.expected_tool_latencies_ms.get(tool_name, self.default_tool_latency_ms),
        )
        prediction = ToolProfile._recent_mean(profile.prediction_ms, self.default_prediction_latency_ms)
        continuation = ToolProfile._recent_mean(profile.continuation_ms, self.default_continuation_latency_ms)
        rollback = ToolProfile._recent_mean(profile.rollback_ms, self.default_rollback_latency_ms)
        hit_rate = profile.hit_rate
        overhead = self.scheduling_overhead_ms + self.verification_overhead_ms
        hit_path = max(estimated_tool, prediction + continuation) + overhead
        miss_path = hit_path + rollback
        sequential_path = estimated_tool + continuation
        expected_saving = sequential_path - (hit_rate * hit_path + (1 - hit_rate) * miss_path)

        if not profile.latencies_ms and profile.total == 0 and tool_name in self.known_fast_tools:
            should_speculate = False
            reason = "known-fast cold-start bypass"
        elif hit_rate < self.min_hit_rate:
            should_speculate = False
            reason = "estimated hit rate below configured minimum"
        elif expected_saving <= self.min_expected_saving_ms:
            should_speculate = False
            reason = "estimated expected saving does not clear break-even threshold"
        else:
            should_speculate = True
            reason = "estimated expected saving clears break-even threshold"
        return GateDecision(
            tool_name=tool_name,
            should_speculate=should_speculate,
            expected_saving_ms=expected_saving,
            estimated_tool_ms=estimated_tool,
            estimated_prediction_ms=prediction,
            estimated_continuation_ms=continuation,
            estimated_hit_rate=hit_rate,
            reason=reason,
        )

    def should_speculate(self, tool_name: str) -> bool:
        return self.evaluate(tool_name).should_speculate

    def record_tool_latency(self, tool_name: str, latency_ms: float) -> None:
        self._validate_measurement(latency_ms)
        ToolProfile._record_recent(self.profile(tool_name).latencies_ms, latency_ms)

    def record_telemetry(
        self,
        tool_name: str,
        *,
        tool_latency_ms: float,
        verified: bool,
        prediction_latency_ms: float | None = None,
        continuation_latency_ms: float | None = None,
        rollback_latency_ms: float | None = None,
    ) -> None:
        self._validate_measurement(tool_latency_ms)
        optional_measurements = (
            prediction_latency_ms,
            continuation_latency_ms,
            rollback_latency_ms,
        )
        for value in optional_measurements:
            if value is not None:
                self._validate_measurement(value)
        profile = self.profile(tool_name)
        profile.latencies_ms.append(tool_latency_ms)
        profile.total += 1
        profile.hits += int(verified)
        for samples, value in (
            (profile.prediction_ms, prediction_latency_ms),
            (profile.continuation_ms, continuation_latency_ms),
            (profile.rollback_ms, rollback_latency_ms),
        ):
            if value is not None:
                ToolProfile._record_recent(samples, value)

    @staticmethod
    def _validate_measurement(value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("latency measurements must be finite and non-negative")
