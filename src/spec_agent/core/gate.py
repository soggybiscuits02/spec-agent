"""Cost-aware online routing between sequential and speculative steps."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .prediction import OutcomePrediction


@dataclass
class ToolProfile:
    """Recent per-tool measurements used by the adaptive router."""

    latencies_ms: list[float] = field(default_factory=list)
    hits: int = 0
    total: int = 0
    recent_outcomes: deque[bool] = field(default_factory=lambda: deque(maxlen=20))
    prediction_ms: list[float] = field(default_factory=list)
    continuation_ms: list[float] = field(default_factory=list)
    rollback_ms: list[float] = field(default_factory=list)
    cancellation_ms: list[float] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        # Use recent outcomes for routing so early cold misses do not poison
        # the estimate forever. Lifetime counters remain available for metrics.
        return (
            sum(self.recent_outcomes) / len(self.recent_outcomes)
            if self.recent_outcomes else 0.5
        )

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
    branch_width: int = 1
    estimated_compute_units: float = 0.0
    estimated_total_latency_ms: float | None = None
    estimated_objective_ms: float | None = None
    posterior_hit_mean: float | None = None
    posterior_hit_std: float | None = None


class AdaptiveSpeculationGate:
    """Choose speculative width using point estimates and an explicit objective.

    The default one-branch router estimates the preemptive hit and miss paths.
    ``choose_branch_width`` exhaustively evaluates widths from zero through the
    caller's cap; it minimizes estimated latency plus ``lambda * compute_units``
    rather than assuming the marginal value of another branch is monotone.

    The model is only as good as its input probabilities, dependency context,
    continuation/token-cost estimates, and contention coefficient. Bayesian
    posterior probabilities are conditional on their support assumptions, not
    automatically calibrated deployment frequencies. This gate is not a
    statistical or no-regression guarantee.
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
        cancellation_latency_ms: float = 1.0,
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
            cancellation_latency_ms,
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
        self.default_cancellation_latency_ms = cancellation_latency_ms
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

    def _estimates(self, tool_name: str) -> tuple[float, float, float, float, float]:
        profile = self.profile(tool_name)
        tool = ToolProfile._recent_mean(
            profile.latencies_ms,
            self.expected_tool_latencies_ms.get(tool_name, self.default_tool_latency_ms),
        )
        prediction = ToolProfile._recent_mean(profile.prediction_ms, self.default_prediction_latency_ms)
        continuation = ToolProfile._recent_mean(profile.continuation_ms, self.default_continuation_latency_ms)
        correction = ToolProfile._recent_mean(profile.rollback_ms, self.default_rollback_latency_ms)
        cancellation = ToolProfile._recent_mean(
            profile.cancellation_ms, self.default_cancellation_latency_ms
        )
        return tool, prediction, continuation, correction, cancellation

    def evaluate(self, tool_name: str) -> GateDecision:
        tool, prediction, continuation, correction, cancellation = self._estimates(tool_name)
        profile = self.profile(tool_name)
        hit_rate = profile.hit_rate
        overhead = self.scheduling_overhead_ms + self.verification_overhead_ms
        hit_path = max(tool, prediction + continuation) + overhead
        in_flight = prediction <= tool < prediction + continuation
        miss_path = max(tool, prediction) + correction + overhead + (cancellation if in_flight else 0.0)
        sequential_path = tool + continuation
        expected_cost = hit_rate * hit_path + (1 - hit_rate) * miss_path
        expected_saving = sequential_path - expected_cost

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
            estimated_tool_ms=tool,
            estimated_prediction_ms=prediction,
            estimated_continuation_ms=continuation,
            estimated_hit_rate=hit_rate,
            reason=reason,
            branch_width=1 if should_speculate else 0,
            estimated_total_latency_ms=expected_cost,
            estimated_objective_ms=expected_cost,
        )

    def choose_branch_width(
        self,
        tool_name: str,
        outcomes: Sequence[OutcomePrediction],
        *,
        max_branches: int,
        compute_units_per_branch: Sequence[float] | None = None,
        compute_weight_ms_per_unit: float = 0.0,
        contention_alpha: float = 0.1,
        selection_overhead_ms: float = 0.0,
        probability_failure_delta: float = 0.05,
    ) -> GateDecision:
        """Select K by enumerating an explicit latency-plus-compute objective.

        ``compute_units_per_branch`` is caller-measured or caller-estimated
        resource work (for example, generated tokens or normalized GPU-seconds).
        If omitted, K>1 is prohibited because its marginal resource cost is
        unknown; it also means no compute penalty is applied to K=1, so a
        positive compute weight requires explicit units. For K branches, the
        hit-mass is the sum of the top-K supplied
        probabilities; residual mass follows the miss/correction path.

        When candidates include a shared Dirichlet concentration, cumulative
        hit mass is reduced by the one-sided Cantelli deviation
        ``sigma*sqrt((1-delta)/delta)`` and clamped to [0, 1]. This gives at
        least ``1-delta`` posterior mass above the bound under the supplied
        mean/variance assumptions, but is conservative and not a frequentist
        calibration guarantee. The stage estimator uses
        ``kappa(K)=1+contention_alpha*(K-1)`` to inflate candidate continuation
        time, charges cancellation on an in-flight mismatch, and conservatively
        multiplies cancellation latency by K when multiple requests must be
        torn down. Enumerating all widths handles non-monotone utilities; the
        resulting choice is optimal only for this stated point-estimate
        objective, not for the unknown real latency/resource distribution.
        """
        if not 1 <= max_branches <= 16:
            raise ValueError("max_branches must be between 1 and 16")
        scalar_values = (
            compute_weight_ms_per_unit, contention_alpha, selection_overhead_ms,
            probability_failure_delta,
        )
        if any(not math.isfinite(value) or value < 0 for value in scalar_values):
            raise ValueError("cost, contention, selection, and delta values must be finite and non-negative")
        if not 0 < probability_failure_delta < 1:
            raise ValueError("probability_failure_delta must be strictly between 0 and 1")
        tool, prediction, continuation, correction, cancellation = self._estimates(tool_name)
        baseline = tool + continuation
        routed_baseline = baseline + selection_overhead_ms
        if not outcomes:
            return GateDecision(
                tool_name=tool_name,
                should_speculate=False,
                expected_saving_ms=-selection_overhead_ms,
                estimated_tool_ms=tool,
                estimated_prediction_ms=prediction,
                estimated_continuation_ms=continuation,
                estimated_hit_rate=0.0,
                reason="predictor abstained",
                branch_width=0,
                estimated_total_latency_ms=routed_baseline,
                estimated_objective_ms=routed_baseline,
            )

        probability_sum = 0.0
        for outcome in outcomes:
            probability = outcome.probability
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("outcome probabilities must be finite real numbers in [0, 1]")
            probability_sum += float(probability)
        if probability_sum > 1 + 1e-9:
            raise ValueError("candidate outcome probabilities must sum to at most one")
        ordered = sorted(outcomes, key=lambda item: (-item.probability, item.output))[:max_branches]
        concentrations = [item.posterior_concentration for item in ordered]
        if any(value is not None for value in concentrations):
            if any(value is None for value in concentrations):
                raise ValueError("posterior concentration must be present for every candidate or none")
            if any(not math.isclose(value, concentrations[0], rel_tol=1e-9) for value in concentrations):
                raise ValueError("candidate outcomes must share one posterior concentration")
        posterior_concentration = concentrations[0] if concentrations else None

        tool, prediction, continuation, correction, cancellation = self._estimates(tool_name)
        overhead = self.scheduling_overhead_ms + self.verification_overhead_ms
        baseline = tool + continuation
        routed_baseline = baseline + selection_overhead_ms
        units = list(compute_units_per_branch or [])
        if compute_weight_ms_per_unit > 0 and not units:
            raise ValueError("positive compute weight requires per-branch compute units")
        if units and len(units) < len(ordered):
            raise ValueError("compute_units_per_branch must cover every candidate")
        if any(not math.isfinite(unit) or unit < 0 for unit in units):
            raise ValueError("compute units must be finite and non-negative")
        max_width = len(ordered) if units else min(1, len(ordered))

        best_width = 0
        best_cost = routed_baseline
        best_latency = routed_baseline
        cumulative_probability = 0.0
        best_units = 0.0
        best_hit_probability = 0.0
        best_hit_mean = 0.0
        best_hit_std: float | None = None
        for width in range(1, max_width + 1):
            cumulative_probability += float(ordered[width - 1].probability)
            posterior_std = (
                math.sqrt(cumulative_probability * (1 - cumulative_probability)
                          / (posterior_concentration + 1))
                if posterior_concentration is not None else None
            )
            cantelli_deviation = (
                posterior_std * math.sqrt((1 - probability_failure_delta) / probability_failure_delta)
                if posterior_std is not None else None
            )
            risk_adjusted_probability = (
                max(0.0, cumulative_probability - cantelli_deviation)
                if cantelli_deviation is not None else cumulative_probability
            )
            contention = 1 + contention_alpha * (width - 1)
            candidate_duration = prediction + contention * continuation
            in_flight = prediction <= tool < candidate_duration
            cancel = cancellation * width if in_flight else 0.0
            hit_latency = max(tool, candidate_duration) + overhead + (cancellation * (width - 1) if in_flight else 0.0)
            miss_latency = max(tool, prediction) + cancel + overhead + correction
            expected_latency = (
                risk_adjusted_probability * hit_latency
                + (1 - risk_adjusted_probability) * miss_latency
            )
            compute_units = sum(units[:width]) if units else 0.0
            expected_latency += selection_overhead_ms
            objective = expected_latency + compute_weight_ms_per_unit * compute_units
            if objective < best_cost:
                best_width = width
                best_cost = objective
                best_latency = expected_latency
                best_units = compute_units
                best_hit_probability = risk_adjusted_probability
                best_hit_mean = cumulative_probability
                best_hit_std = posterior_std

        saving = baseline - best_cost
        if best_width == 0 or saving <= self.min_expected_saving_ms:
            return GateDecision(
                tool_name=tool_name,
                should_speculate=False,
                expected_saving_ms=saving,
                estimated_tool_ms=tool,
                estimated_prediction_ms=prediction,
                estimated_continuation_ms=continuation,
                estimated_hit_rate=best_hit_probability,
                reason="no branch width clears latency-plus-compute break-even",
                branch_width=0,
                estimated_compute_units=best_units,
                estimated_total_latency_ms=best_latency,
                estimated_objective_ms=best_cost,
                posterior_hit_mean=best_hit_mean,
                posterior_hit_std=best_hit_std,
            )
        return GateDecision(
            tool_name=tool_name,
            should_speculate=True,
            expected_saving_ms=saving,
            estimated_tool_ms=tool,
            estimated_prediction_ms=prediction,
            estimated_continuation_ms=continuation,
            estimated_hit_rate=best_hit_probability,
            reason="selected width minimizes estimated latency plus weighted compute",
            branch_width=best_width,
            estimated_compute_units=best_units,
            estimated_total_latency_ms=best_latency,
            estimated_objective_ms=best_cost,
            posterior_hit_mean=best_hit_mean,
            posterior_hit_std=best_hit_std,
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
        cancellation_latency_ms: float | None = None,
    ) -> None:
        self._validate_measurement(tool_latency_ms)
        optional_measurements = (
            prediction_latency_ms,
            continuation_latency_ms,
            rollback_latency_ms,
            cancellation_latency_ms,
        )
        for value in optional_measurements:
            if value is not None:
                self._validate_measurement(value)
        profile = self.profile(tool_name)
        ToolProfile._record_recent(profile.latencies_ms, tool_latency_ms)
        profile.total += 1
        profile.hits += int(verified)
        profile.recent_outcomes.append(bool(verified))
        for samples, value in (
            (profile.prediction_ms, prediction_latency_ms),
            (profile.continuation_ms, continuation_latency_ms),
            (profile.rollback_ms, rollback_latency_ms),
            (profile.cancellation_ms, cancellation_latency_ms),
        ):
            if value is not None:
                ToolProfile._record_recent(samples, value)

    @staticmethod
    def _validate_measurement(value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("latency measurements must be finite and non-negative")
