"""Asynchronous dual-stream runtime for speculative tool execution."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Mapping, Sequence, TypeAlias

from .budget import EpisodeBudgetController
from .calibration import CalibrationAuditor
from .controller import ObservationVerifier, TurnSpeculationController
from .gate import AdaptiveSpeculationGate, GateDecision
from .memory import HistoryTransaction, SpeculativeMemory
from .prediction import OutcomePrediction
from .verifier import AbstractStateExtractor, AbstractToolState, VerificationMode

History: TypeAlias = list[dict[str, Any]]
TargetModel: TypeAlias = Callable[[History], Awaitable[Mapping[str, Any]]]
WorldModel: TypeAlias = Callable[["ToolCall", History], Awaitable[str]]
ToolExecutor: TypeAlias = Callable[["ToolCall"], Awaitable[str]]
MAX_SPECULATIVE_BRANCHES = 16


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("tool call name must be a non-empty string")
        if not isinstance(self.arguments, dict):
            raise TypeError("tool call arguments must be a dictionary")

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": deepcopy(self.arguments)}


@dataclass(frozen=True)
class _SpeculativeCandidate:
    raw_output: str
    normalized_observation: str
    abstract_state: AbstractToolState | None
    probability: float


@dataclass(frozen=True)
class _SpeculationOutcome:
    history: History
    verified: bool
    tool_latency_ms: float
    prediction_latency_ms: float | None
    continuation_latency_ms: float | None
    rollback_latency_ms: float | None
    cancellation_latency_ms: float | None = None
    branch_count: int = 0


class SpeculativeAgentEngine:
    """Run an agent tool step sequentially, speculatively, or adaptively.

    The world model predicts the tool response; only the real tool executor
    interacts with the environment. Callers should only speculate across tools
    whose execution is safe to run once in the ordinary way (for example,
    read-only or idempotent operations). This engine does not issue a second
    tool invocation when a prediction is wrong.
    """

    def __init__(
        self,
        target_llm: TargetModel,
        speculative_world_model: WorldModel,
        verification_mode: str | VerificationMode = VerificationMode.EXACT,
        *,
        verifier: ObservationVerifier | None = None,
        turn_controller: TurnSpeculationController | None = None,
        semantic_verifier: Callable[[str, str], bool] | None = None,
        abstract_state_extractor: AbstractStateExtractor | None = None,
        memory: SpeculativeMemory | None = None,
        adaptive_gate: AdaptiveSpeculationGate | None = None,
        max_speculative_branches: int = 1,
        adaptive_compute_units_per_branch: Sequence[float] | None = None,
        adaptive_compute_weight_ms_per_unit: float = 0.0,
        adaptive_contention_alpha: float = 0.1,
        adaptive_probability_failure_delta: float = 0.05,
        calibration_auditor: CalibrationAuditor | None = None,
        episode_budget_controller: EpisodeBudgetController | None = None,
        llm_timeout_s: float | None = 30.0,
        predictor_timeout_s: float | None = 5.0,
        clean_pass_summary: bool = False,
        enable_counterfactual_synthesis: bool = False,
        counterfactual_transition_confidence: float | None = None,
        workspace_digest_provider: Callable[[ToolCall], str | None] | None = None,
    ) -> None:
        self.target_llm = target_llm
        self.world_model = speculative_world_model
        for name, value in (
            ("llm_timeout_s", llm_timeout_s),
            ("predictor_timeout_s", predictor_timeout_s),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive or None")
        self.llm_timeout_s = llm_timeout_s
        self.predictor_timeout_s = predictor_timeout_s
        if type(clean_pass_summary) is not bool or type(enable_counterfactual_synthesis) is not bool:
            raise TypeError("clean_pass_summary and enable_counterfactual_synthesis must be booleans")
        if clean_pass_summary and VerificationMode(verification_mode) is not VerificationMode.EXACT:
            raise ValueError("clean_pass_summary currently requires exact verification mode")
        if enable_counterfactual_synthesis:
            if not clean_pass_summary:
                raise ValueError("counterfactual synthesis requires clean_pass_summary=True")
            if max_speculative_branches > 2:
                raise ValueError("counterfactual synthesis supports at most two branches")
            if type(counterfactual_transition_confidence) not in (int, float) or not (
                math.isfinite(counterfactual_transition_confidence)
                and 0.5 < counterfactual_transition_confidence <= 1.0
            ):
                raise ValueError("counterfactual_transition_confidence must be explicitly set in (0.5, 1]")
            if not callable(workspace_digest_provider):
                raise ValueError("counterfactual synthesis requires workspace_digest_provider")
        elif counterfactual_transition_confidence is not None or workspace_digest_provider is not None:
            raise ValueError("counterfactual configuration requires enable_counterfactual_synthesis=True")
        self.clean_pass_summary = clean_pass_summary
        self.enable_counterfactual_synthesis = enable_counterfactual_synthesis
        self.counterfactual_transition_confidence = counterfactual_transition_confidence
        self.workspace_digest_provider = workspace_digest_provider
        self._observation_canonicalizer = lambda value: value
        self._counterfactual_synthesizer = None
        if clean_pass_summary or enable_counterfactual_synthesis:
            from spec_agent.tools.canonicalize import canonicalize_clean_pass_summary
            self._observation_canonicalizer = canonicalize_clean_pass_summary
        if enable_counterfactual_synthesis:
            from .synthesizer import CounterfactualStateSynthesizer
            self._counterfactual_synthesizer = CounterfactualStateSynthesizer()
        self.verification_mode = verification_mode
        if turn_controller is not None and verifier is not None and turn_controller.verifier is not verifier:
            raise ValueError("pass either a shared turn_controller or its verifier, not conflicting values")
        self.turn_controller = (
            turn_controller if turn_controller is not None else TurnSpeculationController(verifier)
        )
        # Backward-compatible inspection point; the controller is authoritative.
        self.verifier = self.turn_controller.verifier
        self.semantic_verifier = semantic_verifier
        self.abstract_state_extractor = abstract_state_extractor
        if VerificationMode(verification_mode) is VerificationMode.ABSTRACT and abstract_state_extractor is None:
            raise ValueError("abstract verification requires an abstract_state_extractor")
        if not 1 <= max_speculative_branches <= MAX_SPECULATIVE_BRANCHES:
            raise ValueError(
                f"max_speculative_branches must be between 1 and {MAX_SPECULATIVE_BRANCHES}"
            )
        self.memory = memory or SpeculativeMemory()
        self.adaptive_gate = adaptive_gate
        if adaptive_compute_weight_ms_per_unit < 0 or not math.isfinite(adaptive_compute_weight_ms_per_unit):
            raise ValueError("adaptive compute weight must be finite and non-negative")
        if adaptive_contention_alpha < 0 or not math.isfinite(adaptive_contention_alpha):
            raise ValueError("adaptive contention alpha must be finite and non-negative")
        if (
            not math.isfinite(adaptive_probability_failure_delta)
            or not 0 < adaptive_probability_failure_delta < 1
        ):
            raise ValueError("adaptive probability failure delta must be between zero and one")
        if adaptive_compute_weight_ms_per_unit > 0 and adaptive_compute_units_per_branch is None:
            raise ValueError("positive adaptive compute weight requires per-branch compute units")
        if adaptive_compute_units_per_branch is not None:
            if len(adaptive_compute_units_per_branch) < max_speculative_branches:
                raise ValueError("adaptive compute-unit estimates must cover the branch cap")
            if any(not math.isfinite(value) or value < 0 for value in adaptive_compute_units_per_branch):
                raise ValueError("adaptive compute-unit estimates must be finite and non-negative")
        self.max_speculative_branches = max_speculative_branches
        self.adaptive_compute_units_per_branch = (
            tuple(adaptive_compute_units_per_branch)
            if adaptive_compute_units_per_branch is not None else None
        )
        self.adaptive_compute_weight_ms_per_unit = adaptive_compute_weight_ms_per_unit
        self.adaptive_contention_alpha = adaptive_contention_alpha
        self.adaptive_probability_failure_delta = adaptive_probability_failure_delta
        self.calibration_auditor = calibration_auditor
        self.episode_budget_controller = episode_budget_controller
        self.last_step_metrics: dict[str, Any] = {}
        self._predictor_observation_error: str | None = None

    @staticmethod
    async def _await_with_timeout(awaitable, timeout_s: float | None, label: str):
        if timeout_s is None:
            return await awaitable
        try:
            return await asyncio.wait_for(awaitable, timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"{label} timed out after {timeout_s:g}s") from exc

    async def _call_target(self, history: History) -> Mapping[str, Any]:
        return await self._await_with_timeout(
            self.target_llm(deepcopy(history)), self.llm_timeout_s, "target LLM call"
        )

    async def _call_early_target(self, early_target, history, callback, safe_names):
        return await self._await_with_timeout(
            early_target(deepcopy(history), callback, safe_names),
            self.llm_timeout_s,
            "early-dispatch target LLM call",
        )

    async def _call_predictor(self, awaitable):
        return await self._await_with_timeout(
            awaitable, self.predictor_timeout_s, "world-model prediction"
        )

    async def execute_step_sequential(
        self, history: History, tool_executor: ToolExecutor
    ) -> tuple[History, float]:
        """Baseline: generate call, await tool, then reason on its real output."""
        started = time.perf_counter()
        snapshot = deepcopy(history)
        call = self._tool_call(await self._call_target(snapshot))
        updated, tool_latency_ms = await self._continue_sequential(snapshot, call, tool_executor)
        elapsed = time.perf_counter() - started
        self.last_step_metrics = {
            "tool_latency_ms": tool_latency_ms,
            "verified": None,
            "branch_count": 0,
            "cancellation_latency_ms": None,
            "predictor_observation_error": self._predictor_observation_error,
            "elapsed_seconds": elapsed,
        }
        return updated, elapsed

    async def execute_step_speculative(
        self, history: History, tool_executor: ToolExecutor
    ) -> tuple[History, float, bool | None]:
        """Overlap prediction and target continuation with the real tool call.

        When the target supports incremental tool-call dispatch and the
        executor explicitly marks a tool early-safe, the engine starts only
        that read-only/sandbox-declared tool and prediction while the target
        stream drains. Candidate continuations wait until the final streamed
        call is parsed and compared with the early call. A mismatch/error
        cancels pending preflight tasks and follows the ordinary path.
        """
        started = time.perf_counter()
        transaction = self.memory.begin(history)
        snapshot = transaction.snapshot
        budget = self.episode_budget_controller
        budget_admitted = True
        if budget is not None:
            budget_admitted = (
                not budget.locked_out
                and budget.reserve(
                    self.max_speculative_branches,
                    max_tokens_per_branch=getattr(self.target_llm, "max_completion_tokens", None),
                )
            )
        budget_reservation_active = budget is not None and budget_admitted
        early_call: ToolCall | None = None
        early_real_task: asyncio.Task[tuple[str, float]] | None = None
        early_prediction_task: asyncio.Task[tuple[list[_SpeculativeCandidate], float]] | None = None
        early_continuation_tasks: dict[int, asyncio.Task[tuple[Mapping[str, Any], float]]] = {}
        early_continuation_starter: asyncio.Task[None] | None = None
        early_disabled = False
        safe_names = frozenset(getattr(tool_executor, "early_dispatch_safe_tools", ()) or ())
        early_target = getattr(self.target_llm, "call_with_early_dispatch", None)

        async def start_early(call: ToolCall) -> None:
            nonlocal early_call, early_real_task, early_prediction_task
            nonlocal early_continuation_starter, early_disabled
            if early_disabled or call.name not in safe_names:
                return
            if early_call is not None:
                if call != early_call:
                    early_disabled = True
                    await self._cancel_tasks([
                        early_real_task,
                        early_prediction_task,
                        early_continuation_starter,
                        *early_continuation_tasks.values(),
                    ])
                    early_call = None
                    early_real_task = None
                    early_prediction_task = None
                    early_continuation_starter = None
                    early_continuation_tasks.clear()
                return
            early_call = call
            early_real_task = asyncio.create_task(self._timed_tool(call, tool_executor))
            early_prediction_task = asyncio.create_task(
                self._predict_candidates(call, snapshot, self.max_speculative_branches)
            )

            async def continue_from_early_predictions() -> None:
                try:
                    candidates, _prediction_ms = await early_prediction_task
                except Exception:
                    return
                for index, candidate in enumerate(candidates):
                    early_continuation_tasks[index] = asyncio.create_task(
                        self._continue_candidate(
                            snapshot, call, candidate.normalized_observation
                        )
                    )

            early_continuation_starter = asyncio.create_task(continue_from_early_predictions())

        try:
            if callable(early_target) and safe_names and budget_admitted:
                response = await self._call_early_target(early_target, snapshot, start_early, safe_names)
            else:
                response = await self._call_target(snapshot)
            call = self._tool_call(response)
            if not budget_admitted:
                await self._cancel_tasks([
                    early_real_task, early_prediction_task, early_continuation_starter,
                    *early_continuation_tasks.values(),
                ])
                self.memory.rollback(transaction)
                updated, tool_latency_ms = await self._continue_sequential(snapshot, call, tool_executor)
                elapsed = time.perf_counter() - started
                self.last_step_metrics = {
                    "tool_latency_ms": tool_latency_ms,
                    "verified": None,
                    "branch_count": 0,
                    "early_dispatch_started": False,
                    "early_dispatch_verified": False,
                    "episode_budget": budget.metrics() if budget is not None else None,
                    "elapsed_seconds": elapsed,
                }
                return updated, elapsed, None
            if early_call is not None and call == early_call:
                outcome = await self._continue_speculative(
                    snapshot,
                    call,
                    tool_executor,
                    transaction,
                    prestarted_real_task=early_real_task,
                    prestarted_prediction_task=early_prediction_task,
                    prestarted_continuation_tasks=early_continuation_tasks,
                    prestarted_continuation_starter=early_continuation_starter,
                )
            else:
                await self._cancel_tasks([
                    early_real_task,
                    early_prediction_task,
                    early_continuation_starter,
                    *early_continuation_tasks.values(),
                ])
                if budget_reservation_active and budget is not None:
                    budget.release_branches(self.max_speculative_branches)
                    budget_reservation_active = False
                outcome = await self._continue_speculative(snapshot, call, tool_executor, transaction)
        except BaseException:
            await self._cancel_tasks([
                early_real_task,
                early_prediction_task,
                early_continuation_starter,
                *early_continuation_tasks.values(),
            ])
            if budget_reservation_active and budget is not None:
                budget.release_branches(self.max_speculative_branches)
                budget_reservation_active = False
            if transaction.state.value == "open":
                self.memory.rollback(transaction)
            raise
        elapsed = time.perf_counter() - started
        if budget is not None:
            overshoot_ms = (
                max(0.0, elapsed * 1000 - (outcome.tool_latency_ms or 0.0))
                if not outcome.verified else 0.0
            )
            wasted = outcome.branch_count if not outcome.verified else max(0, outcome.branch_count - 1)
            budget.settle_branches(self.max_speculative_branches, wasted)
            budget_reservation_active = False
            budget.record_outcome(
                verified=outcome.verified,
                wall_clock_overshoot_ms=overshoot_ms,
            )
        self.last_step_metrics = {
            "tool_latency_ms": outcome.tool_latency_ms,
            "prediction_latency_ms": outcome.prediction_latency_ms,
            "continuation_latency_ms": outcome.continuation_latency_ms,
            "rollback_latency_ms": outcome.rollback_latency_ms,
            "cancellation_latency_ms": outcome.cancellation_latency_ms,
            "branch_count": outcome.branch_count,
            "verified": outcome.verified,
            "early_dispatch_started": early_call is not None,
            "early_dispatch_verified": early_call is not None and call == early_call,
            "episode_budget": budget.metrics() if budget is not None else None,
            "calibration": (
                self.calibration_auditor.metrics(
                    call.name, context_key=self._calibration_context_key(call)
                )
                if self.calibration_auditor is not None else None
            ),
            "predictor_observation_error": self._predictor_observation_error,
            "elapsed_seconds": elapsed,
        }
        return outcome.history, elapsed, outcome.verified

    async def execute_step_adaptive(
        self,
        history: History,
        tool_executor: ToolExecutor,
        *,
        gate: AdaptiveSpeculationGate | None = None,
    ) -> tuple[History, float, bool | None, GateDecision]:
        """Choose the sequential fast path or STE from online cost estimates.

        ``verified`` is ``None`` when the gate bypasses speculation. The target
        model generates the tool call once; routing occurs after its tool name
        is known. A gate can be passed per invocation or at engine construction.
        """
        selected_gate = gate or self.adaptive_gate
        if selected_gate is None:
            raise ValueError("execute_step_adaptive requires an AdaptiveSpeculationGate")

        started = time.perf_counter()
        snapshot = deepcopy(history)
        budget = self.episode_budget_controller
        early_real_task: asyncio.Task[tuple[str, float]] | None = None
        early_call: ToolCall | None = None
        early_dispatch_seen = False
        early_disabled = False
        safe_names = frozenset(getattr(tool_executor, "early_dispatch_safe_tools", ()) or ())
        early_target = getattr(self.target_llm, "call_with_early_dispatch", None)

        async def start_early(candidate: ToolCall) -> None:
            nonlocal early_real_task, early_call, early_disabled, early_dispatch_seen
            if early_disabled or candidate.name not in safe_names:
                return
            if early_call is None:
                early_call = candidate
                early_dispatch_seen = True
                early_real_task = asyncio.create_task(self._timed_tool(candidate, tool_executor))
            elif candidate != early_call:
                early_disabled = True
                await self._cancel_tasks([early_real_task])
                early_call = None
                early_real_task = None

        try:
            if callable(early_target) and safe_names and (budget is None or not budget.locked_out):
                response = await self._call_early_target(early_target, snapshot, start_early, safe_names)
            else:
                response = await self._call_target(snapshot)
            call = self._tool_call(response)
        except BaseException:
            await self._cancel_tasks([early_real_task])
            raise
        if early_call is not None and call != early_call:
            await self._cancel_tasks([early_real_task])
            early_real_task = None
        decision = self.turn_controller.evaluate(selected_gate, call.name)
        calibration_context_key = self._calibration_context_key(call)
        calibration_abstained = bool(
            self.calibration_auditor is not None
            and self.calibration_auditor.should_abstain(
                call.name, context_key=calibration_context_key
            )
        )
        if calibration_abstained:
            decision = replace(
                decision,
                should_speculate=False,
                branch_width=0,
                expected_saving_ms=0.0,
                reason="calibration auditor triggered fail-closed abstention",
            )
        selected_width = 1 if decision.should_speculate else 0
        if budget is not None and budget.locked_out:
            decision = replace(
                decision, should_speculate=False, branch_width=0,
                expected_saving_ms=0.0,
                reason=f"episode budget latched sequential lockout: {budget.lockout_reason}",
            )
            selected_width = 0
        precomputed_predictions: Sequence[OutcomePrediction] | None = None
        branch_selection_ms = 0.0
        branch_selection_error: str | None = None
        posterior_provider = getattr(self.world_model, "posterior_outcomes", None)
        cold_known_fast = (
            call.name in selected_gate.known_fast_tools
            and not selected_gate.profile(call.name).latencies_ms
            and selected_gate.profile(call.name).total == 0
        )
        if (
            selected_width > 0
            and not calibration_abstained
            and self.max_speculative_branches > 1
            and callable(posterior_provider)
            and not cold_known_fast
        ):
            selection_started = time.perf_counter()
            try:
                posterior = sorted(
                    posterior_provider(call, self.max_speculative_branches),
                    key=lambda item: (-item.probability, item.output),
                )
                branch_selection_ms = (time.perf_counter() - selection_started) * 1000
                decision = self.turn_controller.choose_branch_width(
                    selected_gate,
                    call.name,
                    posterior,
                    max_branches=self.max_speculative_branches,
                    compute_units_per_branch=self.adaptive_compute_units_per_branch,
                    compute_weight_ms_per_unit=self.adaptive_compute_weight_ms_per_unit,
                    contention_alpha=self.adaptive_contention_alpha,
                    selection_overhead_ms=branch_selection_ms,
                    probability_failure_delta=self.adaptive_probability_failure_delta,
                )
                selected_width = decision.branch_width
                if selected_width:
                    precomputed_predictions = posterior[:selected_width]
            except Exception as exc:
                branch_selection_ms = (time.perf_counter() - selection_started) * 1000
                branch_selection_error = f"{type(exc).__name__}: {exc}"
                decision = self.turn_controller.choose_branch_width(
                    selected_gate,
                    call.name,
                    [],
                    max_branches=self.max_speculative_branches,
                    selection_overhead_ms=branch_selection_ms,
                )
                selected_width = 0

        budget_reservation_active = False
        if budget is not None and selected_width > 0:
            per_branch_cap = getattr(self.target_llm, "max_completion_tokens", None)
            admitted = budget.admissible_branch_count(
                selected_width, max_tokens_per_branch=per_branch_cap
            )
            selected_width = min(selected_width, admitted)
            if selected_width == 0 or not budget.reserve(
                selected_width, max_tokens_per_branch=per_branch_cap
            ):
                selected_width = 0
                decision = replace(
                    decision, should_speculate=False, branch_width=0,
                    expected_saving_ms=0.0,
                    reason=f"episode budget denied speculation: {budget.lockout_reason or 'capacity exhausted'}",
                )
            else:
                budget_reservation_active = True
                if selected_width != decision.branch_width:
                    decision = replace(
                        decision, branch_width=selected_width,
                        reason="branch width capped by episode budget",
                    )

        if selected_width == 0:
            if early_call is not None and early_call == call and early_real_task is not None:
                # The safe preflight already performed this exact tool call.
                # Reuse its result even if the gate abstains; never execute it twice.
                tool_output, tool_latency_ms = await early_real_task
                await self._observe_real_output(call, tool_output)
                updated = self._with_tool_result(
                    snapshot, call, self._normalized_observation(tool_output)
                )
                thought = await self._call_target(updated)
                updated.append({"role": "assistant", "content": self._content(thought)})
            else:
                await self._cancel_tasks([early_real_task])
                updated, tool_latency_ms = await self._continue_sequential(snapshot, call, tool_executor)
            selected_gate.record_tool_latency(call.name, tool_latency_ms)
            elapsed = time.perf_counter() - started
            self.last_step_metrics = {
                "tool_latency_ms": tool_latency_ms,
                "verified": None,
                "branch_count": 0,
                "branch_selection_ms": branch_selection_ms,
                "branch_selection_error": branch_selection_error,
                "cancellation_latency_ms": None,
                "predictor_observation_error": self._predictor_observation_error,
                "calibration": (
                    self.calibration_auditor.metrics(
                        call.name, context_key=self._calibration_context_key(call)
                    )
                    if self.calibration_auditor is not None else None
                ),
                "calibration_abstained": calibration_abstained,
                "early_dispatch_started": early_dispatch_seen,
                "early_dispatch_verified": early_call is not None and call == early_call,
                "episode_budget": budget.metrics() if budget is not None else None,
                "elapsed_seconds": elapsed,
            }
            return updated, elapsed, None, decision

        transaction = self.memory.begin(snapshot)
        try:
            outcome = await self._continue_speculative(
                snapshot,
                call,
                tool_executor,
                transaction,
                max_branches=selected_width,
                precomputed_predictions=precomputed_predictions,
                prestarted_real_task=(
                    early_real_task if early_call is not None and call == early_call else None
                ),
                audit_lower_bound=(
                    decision.estimated_hit_rate
                    if decision.posterior_hit_std is not None else None
                ),
            )
        except BaseException:
            if budget_reservation_active and budget is not None:
                budget.release_branches(selected_width)
            raise
        selected_gate.record_telemetry(
            call.name,
            tool_latency_ms=outcome.tool_latency_ms,
            verified=outcome.verified,
            prediction_latency_ms=outcome.prediction_latency_ms,
            continuation_latency_ms=outcome.continuation_latency_ms,
            rollback_latency_ms=outcome.rollback_latency_ms,
            cancellation_latency_ms=outcome.cancellation_latency_ms,
        )
        elapsed = time.perf_counter() - started
        if budget is not None:
            overshoot_ms = (
                max(0.0, elapsed * 1000 - (outcome.tool_latency_ms or 0.0))
                if not outcome.verified else 0.0
            )
            wasted = outcome.branch_count if not outcome.verified else max(0, outcome.branch_count - 1)
            budget.settle_branches(selected_width, wasted)
            budget_reservation_active = False
            budget.record_outcome(
                verified=outcome.verified,
                wall_clock_overshoot_ms=overshoot_ms,
            )
        self.last_step_metrics = {
            "tool_latency_ms": outcome.tool_latency_ms,
            "prediction_latency_ms": outcome.prediction_latency_ms,
            "branch_selection_ms": branch_selection_ms,
            "continuation_latency_ms": outcome.continuation_latency_ms,
            "rollback_latency_ms": outcome.rollback_latency_ms,
            "cancellation_latency_ms": outcome.cancellation_latency_ms,
            "branch_count": outcome.branch_count,
            "branch_selection_error": branch_selection_error,
            "verified": outcome.verified,
            "predictor_observation_error": self._predictor_observation_error,
            "calibration": (
                self.calibration_auditor.metrics(
                    call.name, context_key=self._calibration_context_key(call)
                )
                if self.calibration_auditor is not None else None
            ),
            "calibration_abstained": calibration_abstained,
            "early_dispatch_started": early_dispatch_seen,
            "early_dispatch_verified": early_call is not None and call == early_call,
            "episode_budget": budget.metrics() if budget is not None else None,
            "elapsed_seconds": elapsed,
        }
        return outcome.history, elapsed, outcome.verified, decision

    def _calibration_context_key(self, call: ToolCall) -> str:
        provider = getattr(self.world_model, "context_fingerprint", None)
        if callable(provider):
            try:
                value = provider(call)
            except Exception:
                return "context-unavailable"
            return value if isinstance(value, str) and value else "context-unavailable"
        return "default"

    @staticmethod
    def _counterfactual_suite_key(call: ToolCall) -> str:
        return call.name + "\\0" + json.dumps(
            call.arguments, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    async def _current_workspace_digest(self, call: ToolCall) -> str | None:
        provider = self.workspace_digest_provider
        if provider is None:
            return None
        try:
            async_provider = getattr(provider, "aget_digest", None)
            if callable(async_provider):
                value = await async_provider(call)
            elif inspect.iscoroutinefunction(provider):
                value = await provider(call)
            else:
                value = await asyncio.to_thread(provider, call)
                if inspect.isawaitable(value):
                    value = await value
        except Exception:
            return None
        return value if isinstance(value, str) and value else None

    async def _observe_real_output(self, call: ToolCall, output: str) -> None:
        """Feed real observations to online predictors and the opt-in fallback."""
        self._predictor_observation_error = None
        observed_output = self._normalized_observation(output)
        observer = getattr(self.world_model, "observe", None)
        if callable(observer):
            try:
                if inspect.iscoroutinefunction(observer):
                    await observer(call, observed_output)
                else:
                    result = await asyncio.to_thread(observer, call, observed_output)
                    if inspect.isawaitable(result):
                        await result
            except Exception as exc:
                # Learning must not fail the user's actual tool operation.
                self._predictor_observation_error = f"{type(exc).__name__}: {exc}"
        if self._counterfactual_synthesizer is not None:
            digest = await self._current_workspace_digest(call)
            if digest is not None:
                try:
                    self._counterfactual_synthesizer.observe(
                        self._counterfactual_suite_key(call), output, digest
                    )
                except Exception as exc:
                    self._predictor_observation_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    async def _cancel_tasks(tasks: Sequence[asyncio.Task[Any] | None]) -> None:
        active = [task for task in tasks if task is not None]
        for task in active:
            if not task.done():
                task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)

    async def _timed_tool(
        self, call: ToolCall, tool_executor: ToolExecutor
    ) -> tuple[str, float]:
        tool_started = time.perf_counter()
        output = await tool_executor(call)
        if not isinstance(output, str):
            raise TypeError("tool executor must return a string")
        return output, (time.perf_counter() - tool_started) * 1000

    async def _continue_sequential(
        self, snapshot: History, call: ToolCall, tool_executor: ToolExecutor
    ) -> tuple[History, float]:
        tool_started = time.perf_counter()
        real_output = await tool_executor(call)
        if not isinstance(real_output, str):
            raise TypeError("tool executor must return a string")
        await self._observe_real_output(call, real_output)
        tool_latency_ms = (time.perf_counter() - tool_started) * 1000
        updated = self._with_tool_result(snapshot, call, self._normalized_observation(real_output))
        thought = await self._call_target(updated)
        updated.append({"role": "assistant", "content": self._content(thought)})
        return updated, tool_latency_ms

    async def _continue_speculative(
        self,
        snapshot: History,
        call: ToolCall,
        tool_executor: ToolExecutor,
        transaction: HistoryTransaction,
        *,
        max_branches: int | None = None,
        precomputed_predictions: Sequence[OutcomePrediction] | None = None,
        prestarted_real_task: asyncio.Task[tuple[str, float]] | None = None,
        prestarted_prediction_task: asyncio.Task[tuple[list[_SpeculativeCandidate], float]] | None = None,
        prestarted_continuation_tasks: dict[int, asyncio.Task[tuple[Mapping[str, Any], float]]] | None = None,
        prestarted_continuation_starter: asyncio.Task[None] | None = None,
        audit_lower_bound: float | None = None,
    ) -> _SpeculationOutcome:
        """Race real execution against bounded outcome branches.

        Prediction and the real tool start together. Candidate continuations
        start only after predictions exist. Once the real observation is
        available, matching branches are retained and every losing local task
        is cancelled before corrected reasoning begins. Remote provider work
        may continue despite local task cancellation.
        """
        branch_limit = self.max_speculative_branches if max_branches is None else max_branches
        if not 1 <= branch_limit <= MAX_SPECULATIVE_BRANCHES:
            raise ValueError(
                f"max_branches must be between 1 and {MAX_SPECULATIVE_BRANCHES}"
            )
        real_task = prestarted_real_task or asyncio.create_task(
            self._timed_tool(call, tool_executor)
        )
        prediction_task = prestarted_prediction_task or asyncio.create_task(
            self._predict_candidates(
                call, snapshot, branch_limit, precomputed_predictions=precomputed_predictions
            )
        )
        continuation_tasks = prestarted_continuation_tasks if prestarted_continuation_tasks is not None else {}
        transaction_finalized = False

        def commit_transaction() -> None:
            nonlocal transaction_finalized
            self.memory.commit(transaction)
            transaction_finalized = True

        async def cancel_and_drain(tasks: list[asyncio.Task[Any]]) -> float:
            pending = [task for task in tasks if not task.done()]
            started = time.perf_counter() if pending else 0.0
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            return (time.perf_counter() - started) * 1000 if pending else 0.0

        def matched_branch(
            candidates: list[_SpeculativeCandidate], real_output: str
        ) -> tuple[int | None, str]:
            actual_observation = self._normalized_observation(real_output)
            actual_state: AbstractToolState | None = None
            if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
                actual_state, actual_observation = self._abstract_observation(real_output)
            def candidate_matches(candidate: _SpeculativeCandidate, _actual: str) -> bool:
                if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
                    return (
                        candidate.abstract_state is not None
                        and actual_state is not None
                        and self.turn_controller.verify(
                            candidate.abstract_state.to_observation(),
                            actual_state.to_observation(),
                        )
                    )
                if self.clean_pass_summary:
                    return self.turn_controller.canonical_match(
                        candidate.normalized_observation,
                        actual_observation,
                        lambda value: value,
                    )
                return self.turn_controller.verify(
                    candidate.raw_output,
                    real_output,
                    mode=self.verification_mode,
                    semantic_verifier=self.semantic_verifier,
                )

            index = self.turn_controller.first_match(candidates, real_output, candidate_matches)
            return index, actual_observation

        def audit_outcome(
            candidates: list[_SpeculativeCandidate],
            actual_observation: str,
            branch_index: int | None,
        ) -> None:
            if self.calibration_auditor is None or not candidates:
                return
            self.calibration_auditor.observe(
                call.name,
                [
                    OutcomePrediction(candidate.normalized_observation, candidate.probability)
                    for candidate in candidates
                ],
                actual_observation,
                selected_lower_bound=audit_lower_bound,
                selected_hit=(branch_index is not None) if audit_lower_bound is not None else None,
                context_key=self._calibration_context_key(call),
            )

        async def corrected(
            real_output: str,
            tool_latency_ms: float,
            actual_observation: str,
            *,
            prediction_ms: float | None,
            continuation_ms: float | None,
            cancel_ms: float | None = None,
        ) -> _SpeculationOutcome:
            nonlocal transaction_finalized
            rollback_started = time.perf_counter()
            rollback = self.memory.rollback(transaction)
            transaction_finalized = True
            corrected_history = self._with_tool_result(rollback, call, actual_observation)
            corrected_thought = await self._call_target(corrected_history)
            corrected_history.append({"role": "assistant", "content": self._content(corrected_thought)})
            rollback_ms = (time.perf_counter() - rollback_started) * 1000
            return _SpeculationOutcome(
                corrected_history, False, tool_latency_ms, prediction_ms,
                continuation_ms, rollback_ms, cancel_ms, len(candidates),
            )

        try:
            # A real tool error should not leave predictor requests running.
            while not prediction_task.done():
                waiters = {prediction_task}
                if not real_task.done():
                    waiters.add(real_task)
                done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                if real_task in done and real_task.exception() is not None:
                    await cancel_and_drain([prediction_task])
                    raise real_task.exception()  # type: ignore[misc]

            try:
                candidates, prediction_ms = prediction_task.result()
            except Exception:
                # Predictor errors fail closed; the sole real tool observation
                # still receives an ordinary target continuation.
                candidates, prediction_ms = [], None
            if prestarted_continuation_starter is not None:
                await prestarted_continuation_starter

            # If the tool completed before predictions were ready, compare now
            # and launch only the matching branch. A known miss spawns no doomed
            # candidate continuation.
            if real_task.done():
                real_output, tool_latency_ms = real_task.result()
                await self._observe_real_output(call, real_output)
                branch_index, actual_observation = matched_branch(candidates, real_output)
                audit_outcome(candidates, actual_observation, branch_index)
                if branch_index is None:
                    cancel_ms = await cancel_and_drain(list(continuation_tasks.values()))
                    return await corrected(
                        real_output, tool_latency_ms, actual_observation,
                        prediction_ms=prediction_ms, continuation_ms=None,
                        cancel_ms=cancel_ms,
                    )
                candidate = candidates[branch_index]
                losers = [
                    task for index, task in continuation_tasks.items()
                    if index != branch_index
                ]
                cancel_ms = await cancel_and_drain(losers)
                continuation_task = continuation_tasks.get(branch_index)
                if continuation_task is None:
                    continuation_task = asyncio.create_task(
                        self._continue_candidate(snapshot, call, candidate.normalized_observation)
                    )
                try:
                    thought, continuation_ms = await continuation_task
                except Exception:
                    return await corrected(
                        real_output, tool_latency_ms, actual_observation,
                        prediction_ms=prediction_ms, continuation_ms=None,
                        cancel_ms=cancel_ms,
                    )
                committed = self._with_tool_result(
                    snapshot, call, candidate.normalized_observation
                )
                committed.append({"role": "assistant", "content": self._content(thought)})
                commit_transaction()
                return _SpeculationOutcome(
                    committed, True, tool_latency_ms, prediction_ms,
                    continuation_ms, None, cancel_ms, len(candidates),
                )

            if not continuation_tasks:
                for index, candidate in enumerate(candidates):
                    continuation_tasks[index] = asyncio.create_task(
                        self._continue_candidate(snapshot, call, candidate.normalized_observation)
                    )

            if continuation_tasks:
                await asyncio.wait(
                    {real_task, *continuation_tasks.values()},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if real_task.done() and real_task.exception() is not None:
                    await cancel_and_drain(list(continuation_tasks.values()))
                    raise real_task.exception()  # type: ignore[misc]
            real_output, tool_latency_ms = await real_task
            await self._observe_real_output(call, real_output)
            branch_index, actual_observation = matched_branch(candidates, real_output)
            audit_outcome(candidates, actual_observation, branch_index)
            if branch_index is None:
                cancel_ms = await cancel_and_drain(list(continuation_tasks.values()))
                return await corrected(
                    real_output, tool_latency_ms, actual_observation,
                    prediction_ms=prediction_ms, continuation_ms=None,
                    cancel_ms=cancel_ms,
                )

            losers = [
                task for index, task in continuation_tasks.items()
                if index != branch_index
            ]
            cancel_ms = await cancel_and_drain(losers)
            selected = continuation_tasks[branch_index]
            if selected.cancelled() or (selected.done() and selected.exception() is not None):
                return await corrected(
                    real_output, tool_latency_ms, actual_observation,
                    prediction_ms=prediction_ms, continuation_ms=None,
                    cancel_ms=cancel_ms,
                )
            try:
                thought, continuation_ms = await selected
            except Exception:
                return await corrected(
                    real_output, tool_latency_ms, actual_observation,
                    prediction_ms=prediction_ms, continuation_ms=None,
                    cancel_ms=cancel_ms,
                )

            candidate = candidates[branch_index]
            committed = self._with_tool_result(
                snapshot, call, candidate.normalized_observation
            )
            committed.append({"role": "assistant", "content": self._content(thought)})
            commit_transaction()
            return _SpeculationOutcome(
                committed, True, tool_latency_ms, prediction_ms,
                continuation_ms, None, cancel_ms, len(candidates),
            )
        except asyncio.CancelledError:
            await asyncio.gather(
                cancel_and_drain([
                    real_task,
                    prediction_task,
                    *continuation_tasks.values(),
                    *([prestarted_continuation_starter] if prestarted_continuation_starter else []),
                ]),
                return_exceptions=True,
            )
            if not transaction_finalized:
                self.memory.rollback(transaction)
                transaction_finalized = True
            raise
        except BaseException:
            await asyncio.gather(
                cancel_and_drain([
                    real_task,
                    prediction_task,
                    *continuation_tasks.values(),
                    *([prestarted_continuation_starter] if prestarted_continuation_starter else []),
                ]),
                return_exceptions=True,
            )
            if not transaction_finalized:
                self.memory.rollback(transaction)
                transaction_finalized = True
            raise

    async def _predict_candidates(
        self,
        call: ToolCall,
        snapshot: History,
        top_k: int,
        *,
        precomputed_predictions: Sequence[OutcomePrediction] | None = None,
    ) -> tuple[list[_SpeculativeCandidate], float]:
        started = time.perf_counter()
        if precomputed_predictions is not None:
            predictions = list(precomputed_predictions[:top_k])
        else:
            multi_predict = getattr(self.world_model, "predict_outcomes", None)
            try:
                if top_k > 1 and callable(multi_predict):
                    predictions = await self._call_predictor(
                        multi_predict(call, deepcopy(snapshot), top_k)
                    )
                else:
                    output = await self._call_predictor(
                        self.world_model(call, deepcopy(snapshot))
                    )
                    predictions = [OutcomePrediction(output, 1.0)]
            except LookupError:
                if self._counterfactual_synthesizer is None:
                    raise
                predictions = []
        if not predictions and self._counterfactual_synthesizer is not None:
            digest = await self._current_workspace_digest(call)
            if digest is not None:
                synthesized = self._counterfactual_synthesizer.predict(
                    self._counterfactual_suite_key(call), digest
                )
                predictions = self.turn_controller.counterfactual_predictions(
                    synthesized,
                    transition_confidence=float(self.counterfactual_transition_confidence),
                    max_branches=top_k,
                )
        if not isinstance(predictions, (list, tuple)):
            raise TypeError("predict_outcomes must return a list or tuple")
        if len(predictions) > top_k:
            raise ValueError("predict_outcomes returned more than the configured branch limit")
        total_probability = 0.0
        candidates: list[_SpeculativeCandidate] = []
        seen_observations: dict[str, int] = {}
        for prediction in predictions:
            if not isinstance(prediction, OutcomePrediction):
                raise TypeError("each outcome must be an OutcomePrediction")
            if type(prediction.probability) not in (int, float):
                raise TypeError("outcome probability must be a real number")
            probability = float(prediction.probability)
            if not 0 <= probability <= 1 or not math.isfinite(probability):
                raise ValueError("outcome probability must be finite and in [0, 1]")
            total_probability += probability
            if total_probability > 1 + 1e-9:
                raise ValueError("outcome probabilities must sum to at most one")
            abstract_state: AbstractToolState | None = None
            normalized = self._normalized_observation(prediction.output)
            if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
                abstract_state, normalized = self._abstract_observation(prediction.output)
            if normalized in seen_observations:
                existing_index = seen_observations[normalized]
                existing = candidates[existing_index]
                candidates[existing_index] = _SpeculativeCandidate(
                    existing.raw_output,
                    existing.normalized_observation,
                    existing.abstract_state,
                    existing.probability + probability,
                )
                continue
            seen_observations[normalized] = len(candidates)
            candidates.append(
                _SpeculativeCandidate(
                    prediction.output, normalized, abstract_state, probability
                )
            )
        return candidates, (time.perf_counter() - started) * 1000

    async def _continue_candidate(
        self, snapshot: History, call: ToolCall, normalized_output: str
    ) -> tuple[Mapping[str, Any], float]:
        speculative_history = self._with_tool_result(snapshot, call, normalized_output)
        started = time.perf_counter()
        thought = await self._call_target(speculative_history)
        return thought, (time.perf_counter() - started) * 1000

    def _abstract_observation(self, output: str) -> tuple[AbstractToolState, str]:
        assert self.abstract_state_extractor is not None
        state = self.abstract_state_extractor(output)
        if not isinstance(state, AbstractToolState):
            raise TypeError("abstract state extractor must return AbstractToolState")
        return state, state.to_observation()

    def _normalized_observation(self, output: str) -> str:
        if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
            _state, observation = self._abstract_observation(output)
            return observation
        return self._observation_canonicalizer(output)

    @staticmethod
    def _tool_call(response: Mapping[str, Any]) -> ToolCall:
        try:
            name = response["tool"]
            arguments = response.get("args", {})
        except (KeyError, AttributeError) as exc:
            raise ValueError("target response must contain a 'tool' name and optional 'args'") from exc
        return ToolCall(name=name, arguments=arguments)

    @staticmethod
    def _content(response: Mapping[str, Any]) -> Any:
        if not isinstance(response, Mapping) or "content" not in response:
            raise ValueError("target response must contain 'content' when continuing after a tool")
        return response["content"]

    @staticmethod
    def _with_tool_result(history: History, call: ToolCall, output: str) -> History:
        return deepcopy(history) + [
            {"role": "assistant", "tool_call": call.as_dict()},
            {"role": "tool", "name": call.name, "content": output},
        ]
