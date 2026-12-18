"""Turn correlation and speculation lifecycle for the HTTP proxy."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import math
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from spec_agent.core.budget import EpisodeBudgetController
from spec_agent.core.calibration import CalibrationAuditor
from spec_agent.core.controller import TurnSpeculationController
from spec_agent.core.gate import AdaptiveSpeculationGate, GateDecision
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.core.synthesizer import CounterfactualStateSynthesizer
from spec_agent.proxy_buffer import InFlightSSEBuffer
from spec_agent.proxy_formats import WireFormatAdapter
from spec_agent.proxy_turn import (
    ContextualToolCall,
    ObservedToolBatch,
    ObservedToolTurn,
    canonical_digest,
)
from spec_agent.tools.canonicalize import canonicalize_pytest_output

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "upgrade",
}
_WORKSPACE_DIGEST_HEADER = "x-spec-agent-workspace-digest"


@dataclass
class _PrefetchCandidate:
    prediction: OutcomePrediction
    buffer: InFlightSSEBuffer
    headers_future: asyncio.Future[tuple[int, str, list[tuple[str, str]]] | None]
    task: asyncio.Task[None] | None = None
    request_id: str | None = None
    slot_released: bool = False
    started_at: float = 0.0
    cancelled: bool = False
    waste_recorded: bool = False


@dataclass
class _PendingToolTurn:
    adapter: WireFormatAdapter
    call: ContextualToolCall
    tool_call_id: str
    assistant_message: Any
    request_body: dict[str, Any]
    upstream_path: str
    request_headers: list[tuple[str, str]]
    auth_fingerprint: str
    header_fingerprint: str
    envelope_fingerprint: str
    prefix_fingerprint: str
    context_key: str | None
    created_at: float
    predictions: list[OutcomePrediction]
    selected_predictions: list[OutcomePrediction]
    decision: GateDecision | None
    selected_lower_bound: float | None
    prediction_latency_ms: float
    completion_cap: int | None
    candidates: dict[str, _PrefetchCandidate]
    candidate_bodies: dict[str, dict[str, Any]]
    prefix_items: list[dict[str, Any]] | None = None
    tool_calls: tuple[ContextualToolCall, ...] = ()
    tool_call_ids: tuple[str, ...] = ()
    call_predictions: tuple[OutcomePrediction | None, ...] = ()
    call_lower_bounds: tuple[float | None, ...] = ()
    predicted_outputs: tuple[str, ...] = ()
    candidate_output_key: str | None = None
    accepted_outputs: tuple[str, ...] | None = None
    gate_tool_name: str | None = None
    parallel: bool = False
    branch_count: int = 0
    observed_gap_ms: float = 0.0
    finished: bool = False
    counterfactual_used: bool = False


class TurnAheadProxyCoordinator:
    """Correlate single-tool turns, learn outputs, and govern speculative lanes.

    The coordinator never invokes tools. Its default predictor is process-local
    and keyed by exact tool name/arguments plus an optional caller-supplied
    workspace digest header. Without that header, predictions are unscoped
    hints; exact request/result matching is still required before a candidate
    response can be served. No output/prompt persistence is enabled.
    """

    def __init__(
        self,
        proxy: "OpenAIChatCompletionsProxy",
        *,
        adaptive_gate: AdaptiveSpeculationGate | None = None,
        bayesian_model: Any | None = None,
        calibration_auditor: CalibrationAuditor | None = None,
        episode_budget_controller: EpisodeBudgetController | None = None,
        max_speculative_branches: int = 1,
        max_speculative_completion_tokens: int = 512,
        max_pending_turns: int = 32,
        pending_ttl_seconds: float = 120.0,
        max_session_rewrites: int = 512,
        parallel_safe_tools: frozenset[str] = frozenset(),
        max_parallel_tools: int = 4,
        parallel_failure_delta: float = 0.05,
        output_canonicalizer: Callable[[str], str] = canonicalize_pytest_output,
        clean_pass_summary: bool = False,
        enable_counterfactual_synthesis: bool = False,
        counterfactual_transition_confidence: float | None = None,
        enable_session_rewrites: bool = True,
        turn_controller: TurnSpeculationController | None = None,
    ) -> None:
        if type(max_speculative_branches) is not int or not 1 <= max_speculative_branches <= 16:
            raise ValueError("max_speculative_branches must be an integer between 1 and 16")
        if type(max_speculative_completion_tokens) is not int or max_speculative_completion_tokens < 1:
            raise ValueError("max_speculative_completion_tokens must be a positive integer")
        if type(max_pending_turns) is not int or max_pending_turns < 1:
            raise ValueError("max_pending_turns must be a positive integer")
        if type(max_session_rewrites) is not int or max_session_rewrites < 1:
            raise ValueError("max_session_rewrites must be a positive integer")
        if type(max_parallel_tools) is not int or not 2 <= max_parallel_tools <= 16:
            raise ValueError("max_parallel_tools must be between 2 and 16")
        if not 0 < parallel_failure_delta < 1:
            raise ValueError("parallel_failure_delta must be between zero and one")
        if not 0 < pending_ttl_seconds < float("inf"):
            raise ValueError("pending_ttl_seconds must be finite and positive")
        self.proxy = proxy
        self.max_speculative_branches = max_speculative_branches
        self.max_speculative_completion_tokens = max_speculative_completion_tokens
        self.max_pending_turns = max_pending_turns
        self.pending_ttl_seconds = float(pending_ttl_seconds)
        self.max_session_rewrites = max_session_rewrites
        self.parallel_safe_tools = parallel_safe_tools
        self.max_parallel_tools = max_parallel_tools
        self.parallel_failure_delta = parallel_failure_delta
        if not callable(output_canonicalizer):
            raise ValueError("output_canonicalizer must be callable")
        self.output_canonicalizer = output_canonicalizer
        self.clean_pass_summary = bool(clean_pass_summary)
        self.enable_counterfactual_synthesis = bool(enable_counterfactual_synthesis)
        self.counterfactual_transition_confidence = counterfactual_transition_confidence
        self.counterfactual_synthesizer = (
            CounterfactualStateSynthesizer() if self.enable_counterfactual_synthesis else None
        )
        self.enable_session_rewrites = bool(enable_session_rewrites)
        self._session_rewrites: OrderedDict[
            tuple[str, str, tuple[str, ...], str], tuple[str, ...]
        ] = OrderedDict()
        self._session_context = f"process:{uuid.uuid4().hex}"
        self.model = bayesian_model or proxy._make_bayesian_model()
        self.gate = adaptive_gate or AdaptiveSpeculationGate(known_fast_tools=frozenset())
        self.turn_controller = (
            turn_controller if turn_controller is not None else TurnSpeculationController()
        )
        self.auditor = calibration_auditor or CalibrationAuditor()
        self.budget = episode_budget_controller or EpisodeBudgetController(
            max_wasted_continuation_tokens=32_768,
            max_aborted_branches=64,
            max_consecutive_misses=3,
        )
        self._pending: dict[int, _PendingToolTurn] = {}
        self.stats: dict[str, float | int] = {
            "turns_observed": 0,
            "prefetch_attempts": 0,
            "speculative_hits": 0,
            "speculative_misses": 0,
            "aborted_branches": 0,
            "session_rewrite_hits": 0,
            "prefetch_ready_lead_ms": 0.0,
            "prefetch_ready_lead_samples": 0,
            "counterfactual_predictions": 0,
            "counterfactual_summary_matches": 0,
        }

    @staticmethod
    def _header_value(headers: list[tuple[str, str]], key: str) -> str | None:
        values = [value for name, value in headers if name.lower() == key]
        return values[0] if len(values) == 1 else None

    @classmethod
    def _auth_fingerprint(cls, headers: list[tuple[str, str]]) -> str:
        credentials = []
        for name, value in headers:
            if name.lower() in {"authorization", "x-api-key"}:
                credentials.append((name.lower(), hashlib.sha256(value.encode("utf-8")).hexdigest()))
        return canonical_digest(sorted(credentials))

    @classmethod
    def _header_fingerprint(cls, headers: list[tuple[str, str]]) -> str:
        ignored = _HOP_BY_HOP | {
            "host", "content-length", "accept-encoding", "expect", "proxy-connection",
        }
        values: list[tuple[str, str]] = []
        for name, value in headers:
            lower = name.lower()
            if lower in ignored:
                continue
            if lower in {"authorization", "x-api-key", _WORKSPACE_DIGEST_HEADER}:
                value = hashlib.sha256(value.encode("utf-8")).hexdigest()
            values.append((lower, value))
        return canonical_digest(sorted(values))

    @staticmethod
    def _envelope_fingerprint(
        request_body: dict[str, Any], adapter: WireFormatAdapter
    ) -> str:
        envelope = {
            key: value for key, value in request_body.items()
            if key != adapter.history_key
        }
        return canonical_digest(envelope)

    def remember_session_rewrite(
        self, pending: _PendingToolTurn, contents: str | tuple[str, ...]
    ) -> None:
        if not self.enable_session_rewrites:
            return
        tool_call_ids = getattr(pending, "tool_call_ids", ()) or (pending.tool_call_id,)
        canonical_contents = (contents,) if isinstance(contents, str) else tuple(contents)
        if len(tool_call_ids) != len(canonical_contents):
            return
        key = (
            pending.auth_fingerprint,
            pending.adapter.name,
            tool_call_ids,
            pending.prefix_fingerprint,
        )
        self._session_rewrites[key] = canonical_contents
        self._session_rewrites.move_to_end(key)
        while len(self._session_rewrites) > self.max_session_rewrites:
            self._session_rewrites.popitem(last=False)

    def rewrite_session_history(
        self,
        request_body: dict[str, Any] | None,
        headers: list[tuple[str, str]],
        adapter: WireFormatAdapter,
    ) -> int:
        if (
            not self.enable_session_rewrites
            or request_body is None
            or not adapter.eligible_request(request_body)
        ):
            return 0
        auth = self._auth_fingerprint(headers)
        rewritten = 0
        for key, contents in list(self._session_rewrites.items()):
            if key[0] != auth or key[1] != adapter.name:
                continue
            if adapter.rewrite_history_results(request_body, key[2], key[3], contents):
                self._session_rewrites.move_to_end(key)
                rewritten += 1
                self.stats["session_rewrite_hits"] += 1
        return rewritten

    @staticmethod
    def _synthesis_suite_key(
        call: ContextualToolCall, auth_fingerprint: str, protocol: str
    ) -> str:
        return canonical_digest({
            "kind": "counterfactual-test-summary-v1",
            "protocol": protocol,
            "auth": auth_fingerprint,
            "tool": call.name,
            "arguments": call.arguments,
        })

    async def _context_key(self, headers: list[tuple[str, str]]) -> str | None:
        value = self._header_value(headers, _WORKSPACE_DIGEST_HEADER)
        if value is None:
            fingerprint = self.proxy.workspace_fingerprint
            if fingerprint is None:
                return self._session_context
            async_get = getattr(fingerprint, "aget_digest", None)
            if callable(async_get):
                digest = await async_get(None)
            else:
                digest = await asyncio.to_thread(fingerprint, None)
            return "workspace:" + digest if digest is not None else None
        if not value or len(value) > 256 or not value.isascii():
            return None
        return "caller:" + hashlib.sha256(value.encode("ascii")).hexdigest()

    @staticmethod
    def _completion_cap(request_body: dict[str, Any]) -> int | None:
        values = [
            request_body[key]
            for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
            if key in request_body
        ]
        if not values or any(type(value) is not int or value < 1 for value in values):
            return None
        return min(values)

    def take_pending(
        self,
        request_body: dict[str, Any] | None,
        headers: list[tuple[str, str]],
        adapter: WireFormatAdapter,
    ) -> _PendingToolTurn | None:
        if request_body is None:
            return None
        auth = self._auth_fingerprint(headers)
        referenced_ids = set(adapter.referenced_tool_call_ids(request_body))
        if not adapter.eligible_request(request_body):
            # An ineligible server-managed continuation can never consume a
            # speculative branch. Cancel one uniquely correlated pending lane.
            matches = [
                (key, pending) for key, pending in self._pending.items()
                if pending.auth_fingerprint == auth
                and pending.adapter.name == adapter.name
                and referenced_ids.intersection(pending.tool_call_ids or (pending.tool_call_id,))
            ]
            if len(matches) == 1:
                key, pending = matches[0]
                self._pending.pop(key, None)
                return pending
            return None
        history = adapter.history_items(request_body)
        if history is None:
            return None
        matches = [
            (key, pending) for key, pending in self._pending.items()
            if pending.adapter.name == adapter.name
            and referenced_ids.intersection(pending.tool_call_ids or (pending.tool_call_id,))
        ]
        same_auth = [(key, pending) for key, pending in matches if pending.auth_fingerprint == auth]
        if len(same_auth) == 1:
            key, pending = same_auth[0]
            self._pending.pop(key, None)
            return pending
        # If IDs were rewritten or removed, use an exact preceding-message
        # prefix to cancel only one unambiguous pending lane for this credential.
        messages = history
        prefix_matches: list[tuple[int, _PendingToolTurn]] = []
        try:
            for key, pending in self._pending.items():
                if pending.auth_fingerprint != auth or pending.adapter.name != adapter.name:
                    continue
                original_messages = pending.adapter.history_items(pending.request_body)
                if (
                    original_messages is not None
                    and len(messages) >= len(original_messages)
                    and canonical_digest(messages[:len(original_messages)])
                    == canonical_digest(original_messages)
                ):
                    prefix_matches.append((key, pending))
        except (TypeError, ValueError):
            return None
        if len(prefix_matches) == 1:
            key, pending = prefix_matches[0]
            self._pending.pop(key, None)
            return pending
        return None

    @staticmethod
    def _parallel_gate_tool_name(calls: tuple[ContextualToolCall, ...]) -> str:
        names = ",".join(sorted(call.name for call in calls))
        return f"parallel:{names}"

    @staticmethod
    def _frechet_joint_lcb(marginal_lower_bounds: tuple[float, ...]) -> float:
        if not marginal_lower_bounds:
            return 0.0
        return max(0.0, sum(marginal_lower_bounds) - (len(marginal_lower_bounds) - 1))

    def _marginal_cantelli_lcb(self, prediction: OutcomePrediction, delta: float) -> float:
        probability = float(prediction.probability)
        variance = prediction.posterior_variance
        if variance is None:
            return probability
        if not math.isfinite(variance) or variance < 0:
            return 0.0
        deviation = math.sqrt(variance) * math.sqrt((1 - delta) / delta)
        return max(0.0, min(1.0, probability - deviation))

    async def register_assistant_turn(
        self,
        request_body: dict[str, Any] | None,
        headers: list[tuple[str, str]],
        upstream_path: str,
        adapter: WireFormatAdapter,
        observed: ObservedToolTurn | ObservedToolBatch | None,
    ) -> None:
        if request_body is None or observed is None or not adapter.eligible_request(request_body):
            return
        messages = adapter.history_items(request_body)
        if messages is None:
            return
        if isinstance(observed, ObservedToolBatch):
            raw_calls = observed.calls
            tool_call_ids = observed.tool_call_ids
        else:
            raw_calls = (observed.call,)
            tool_call_ids = (observed.tool_call_id,)
        if (
            not raw_calls
            or len(raw_calls) != len(tool_call_ids)
            or len(set(tool_call_ids)) != len(tool_call_ids)
        ):
            return
        context = await self._context_key(headers)
        calls = tuple(ContextualToolCall(call.name, call.arguments, context) for call in raw_calls)
        prefix = adapter.assistant_prefix(request_body, observed.assistant_message)
        if prefix is None:
            return
        auth = self._auth_fingerprint(headers)
        previous_keys = [
            key for key, pending in self._pending.items()
            if pending.auth_fingerprint == auth
            and pending.adapter.name == adapter.name
            and set(pending.tool_call_ids or (pending.tool_call_id,)).intersection(tool_call_ids)
        ]
        for key in previous_keys:
            await self.discard(self._pending.pop(key))

        parallel = len(calls) > 1
        started = time.perf_counter()
        predictions: list[OutcomePrediction] = []
        call_predictions: tuple[OutcomePrediction | None, ...]
        call_lower_bounds: tuple[float | None, ...]
        try:
            if parallel:
                prediction_rows = [self.model.posterior_outcomes(call, 1) for call in calls]
                call_predictions = tuple(row[0] if row else None for row in prediction_rows)
                call_lower_bounds = tuple(
                    self._marginal_cantelli_lcb(prediction, self.parallel_failure_delta / len(calls))
                    if prediction is not None else None
                    for prediction in call_predictions
                )
            else:
                predictions = self.model.posterior_outcomes(calls[0], self.max_speculative_branches)
                call_predictions = (predictions[0] if predictions else None,)
                call_lower_bounds = (None,)
        except Exception:
            predictions = []
            call_predictions = tuple(None for _ in calls)
            call_lower_bounds = tuple(None for _ in calls)
        counterfactual_used = False
        if (
            not parallel
            and not predictions
            and self.enable_counterfactual_synthesis
            and self.counterfactual_synthesizer is not None
            and context is not None
            and context.startswith(("workspace:", "caller:"))
        ):
            suite_key = self._synthesis_suite_key(calls[0], self._auth_fingerprint(headers), adapter.name)
            synthesized = self.counterfactual_synthesizer.predict(suite_key, context)
            predictions = self.turn_controller.counterfactual_predictions(
                synthesized,
                transition_confidence=float(self.counterfactual_transition_confidence),
                max_branches=self.max_speculative_branches,
            )
            if predictions:
                counterfactual_used = True
                self.stats["counterfactual_predictions"] += len(predictions)
        if not parallel:
            unique_predictions: dict[str, OutcomePrediction] = {}
            for prediction in predictions:
                unique_predictions.setdefault(prediction.output, prediction)
            predictions = list(unique_predictions.values())
            call_predictions = (predictions[0] if predictions else None,)
        prediction_ms = (time.perf_counter() - started) * 1000
        cap = self._completion_cap(request_body)
        decision: GateDecision | None = None
        selected: list[OutcomePrediction] = []
        lower_bound: float | None = None
        candidate_bodies: dict[str, dict[str, Any]] = {}
        predicted_outputs: tuple[str, ...] = ()
        candidate_output_key: str | None = None
        gate_tool_name = calls[0].name if not parallel else self._parallel_gate_tool_name(calls)
        width = 0

        if (
            parallel
            and len(calls) <= self.max_parallel_tools
            and self.proxy.parallel_safe_tools
            and all(call.name in self.proxy.parallel_safe_tools for call in calls)
            and all(prediction is not None for prediction in call_predictions)
            and all(
                bound is not None and bound >= getattr(self.gate, "min_hit_rate", 0.0)
                for bound in call_lower_bounds
            )
            and request_body.get("stream") is True
            and cap is not None
            and cap <= self.max_speculative_completion_tokens
        ):
            predicted_outputs = tuple(
                prediction.output for prediction in call_predictions if prediction is not None
            )
            candidate_output_key = canonical_digest(list(predicted_outputs))
            joint_lcb = self._frechet_joint_lcb(
                tuple(float(bound) for bound in call_lower_bounds if bound is not None)
            )
            joint_prediction = OutcomePrediction(candidate_output_key, joint_lcb)
            predictions = [joint_prediction]
            try:
                decision = self.turn_controller.choose_branch_width(self.gate,
                    gate_tool_name, [joint_prediction], max_branches=1
                )
                width = min(1, decision.branch_width)
                if width:
                    selected = [joint_prediction]
                    lower_bound = decision.estimated_hit_rate
                    candidate_body = adapter.candidate_batch_body(
                        request_body, prefix, observed.assistant_message,
                        tool_call_ids, predicted_outputs,
                    )
                    if any(len(output.encode("utf-8")) > 128 * 1024 for output in predicted_outputs):
                        width = 0
                    else:
                        encoded = json.dumps(
                            candidate_body, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False,
                        ).encode("utf-8")
                        if len(encoded) > self.proxy.max_request_bytes:
                            width = 0
                        else:
                            candidate_bodies[candidate_output_key] = candidate_body
            except Exception:
                decision = None
                width = 0
                selected = []
                candidate_bodies.clear()
        elif (
            not parallel
            and predictions
            and request_body.get("stream") is True
            and cap is not None
            and cap <= self.max_speculative_completion_tokens
        ):
            try:
                decision = self.turn_controller.choose_branch_width(self.gate,
                    calls[0].name,
                    predictions,
                    max_branches=self.max_speculative_branches,
                    compute_units_per_branch=[1.0] * len(predictions),
                    compute_weight_ms_per_unit=self.proxy.prefetch_compute_weight_ms_per_unit,
                )
                width = decision.branch_width
                selected = predictions[:width]
                for prediction in selected:
                    if len(prediction.output.encode("utf-8")) > 128 * 1024:
                        width = 0
                        break
                    candidate_output_key = prediction.output
                    candidate_body = adapter.candidate_body(
                        request_body, prefix, observed, prediction.output
                    )
                    encoded = json.dumps(
                        candidate_body, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False,
                    ).encode("utf-8")
                    if len(encoded) > self.proxy.max_request_bytes:
                        width = 0
                        break
                    candidate_bodies[prediction.output] = candidate_body
                if width == 0:
                    selected = []
                    candidate_bodies.clear()
                else:
                    selected = selected[:width]
                    candidate_bodies = {item.output: candidate_bodies[item.output] for item in selected}
                    candidate_output_key = selected[0].output if selected else None
                    if decision.posterior_hit_std is not None:
                        lower_bound = decision.estimated_hit_rate
            except Exception:
                decision = None
                width = 0
                selected = []
                candidate_bodies.clear()

        pending = _PendingToolTurn(
            adapter=adapter,
            call=calls[0],
            tool_call_id=tool_call_ids[0],
            assistant_message=copy.deepcopy(observed.assistant_message),
            request_body=copy.deepcopy(request_body),
            upstream_path=upstream_path,
            request_headers=list(headers),
            auth_fingerprint=auth,
            header_fingerprint=self._header_fingerprint(headers),
            envelope_fingerprint=self._envelope_fingerprint(request_body, adapter),
            prefix_fingerprint=canonical_digest(prefix),
            context_key=context,
            created_at=time.perf_counter(),
            predictions=predictions,
            selected_predictions=selected,
            decision=decision,
            selected_lower_bound=lower_bound,
            prediction_latency_ms=prediction_ms,
            completion_cap=cap,
            candidates={},
            candidate_bodies=candidate_bodies,
            prefix_items=copy.deepcopy(prefix),
            tool_calls=calls,
            tool_call_ids=tool_call_ids,
            call_predictions=call_predictions,
            call_lower_bounds=call_lower_bounds,
            predicted_outputs=predicted_outputs,
            candidate_output_key=candidate_output_key,
            gate_tool_name=gate_tool_name,
            parallel=parallel,
            branch_count=width,
            counterfactual_used=counterfactual_used,
        )
        if width and (
            self.budget.locked_out
            or self.proxy._active_prefetches + width > self.proxy.max_concurrent_prefetches
        ):
            width = 0
        if width and not self.budget.reserve(width, max_tokens_per_branch=cap):
            width = 0
        if width == 0:
            pending.selected_predictions = []
            pending.selected_lower_bound = None
            pending.candidate_bodies.clear()
            pending.branch_count = 0
        if len(self._pending) >= self.max_pending_turns:
            oldest_key = min(self._pending, key=lambda item: self._pending[item].created_at)
            await self.discard(self._pending.pop(oldest_key))
        self._pending[id(pending)] = pending
        if width:
            self.stats["prefetch_attempts"] += width
            for prediction in pending.selected_predictions:
                output_key = prediction.output
                candidate_body = pending.candidate_bodies[output_key]
                pending.candidates[output_key] = self.proxy._start_prefetch(
                    pending, prediction, candidate_body
                )

    async def observe_tool_result(
        self,
        pending: _PendingToolTurn,
        request_body: dict[str, Any] | None,
        headers: list[tuple[str, str]],
        upstream_path: str,
        now: float,
    ) -> tuple[str | None, bool, _PrefetchCandidate | None]:
        """Learn all correlated results and return only an exact all-hit candidate."""
        if (
            self._auth_fingerprint(headers) != pending.auth_fingerprint
            or request_body is None
            or not pending.adapter.eligible_request(request_body)
        ):
            return None, False, None
        tool_call_ids = pending.tool_call_ids or (pending.tool_call_id,)
        calls = pending.tool_calls or (pending.call,)
        predictions = pending.call_predictions or tuple(
            pending.predictions[:1] if pending.predictions else [None]
        )
        lower_bounds = pending.call_lower_bounds or tuple(None for _ in calls)
        observations = pending.adapter.tool_result_observations(request_body)
        raw_observed_by_id = {
            call_id: observations[call_id]
            for call_id in tool_call_ids if call_id in observations
        }
        observed_by_id = {
            call_id: self.output_canonicalizer(output)
            for call_id, output in raw_observed_by_id.items()
        }
        self.stats["turns_observed"] += len(observed_by_id)
        call_by_id = dict(zip(tool_call_ids, calls))
        prediction_by_id = dict(zip(tool_call_ids, predictions))
        lower_bound_by_id = dict(zip(tool_call_ids, lower_bounds))
        for call_id, output in observed_by_id.items():
            call = call_by_id[call_id]
            prediction = prediction_by_id.get(call_id)
            lower_bound = lower_bound_by_id.get(call_id)
            try:
                result = await asyncio.to_thread(self.model.observe, call, output)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass
            if (
                not pending.parallel
                and self.enable_counterfactual_synthesis
                and self.counterfactual_synthesizer is not None
                and pending.context_key is not None
            ):
                suite_key = self._synthesis_suite_key(
                    call, pending.auth_fingerprint, pending.adapter.name
                )
                try:
                    self.counterfactual_synthesizer.observe(
                        suite_key, raw_observed_by_id[call_id], pending.context_key
                    )
                except (KeyError, TypeError, ValueError):
                    self.counterfactual_synthesizer.clear(suite_key)
            if pending.parallel and prediction is not None:
                try:
                    self.auditor.observe(
                        call.name, [prediction], output,
                        selected_lower_bound=lower_bound,
                        selected_hit=(output == prediction.output) if lower_bound is not None else None,
                        context_key=call.context_key or "context-unavailable",
                    )
                except Exception:
                    pass
        outputs = pending.adapter.tool_result_outputs(request_body, tool_call_ids)
        if outputs is None or len(observed_by_id) != len(tool_call_ids):
            return None, False, None
        outputs = tuple(self.output_canonicalizer(output) for output in outputs)
        gap_ms = max(0.0, (now - pending.created_at) * 1000)
        pending.observed_gap_ms = gap_ms
        if pending.branch_count == 0:
            try:
                self.gate.record_tool_latency(pending.gate_tool_name or pending.call.name, gap_ms)
            except Exception:
                pass

        if pending.parallel:
            all_outputs_match = all(
                prediction is not None and self.turn_controller.canonical_match(
                    output, prediction.output, lambda value: value
                )
                for prediction, output in zip(predictions, outputs)
            )
            output_key = canonical_digest(list(outputs))
        else:
            output = outputs[0]
            all_outputs_match = any(
                self.turn_controller.canonical_match(candidate_output, output, lambda value: value)
                for candidate_output in pending.candidates
            )
            output_key = output
            if pending.predictions:
                try:
                    self.auditor.observe(
                        pending.call.name,
                        pending.selected_predictions or pending.predictions,
                        output,
                        selected_lower_bound=pending.selected_lower_bound,
                        selected_hit=(output in {item.output for item in pending.selected_predictions})
                        if pending.selected_lower_bound is not None else None,
                        context_key=pending.context_key or "context-unavailable",
                    )
                except Exception:
                    pass

        candidate = pending.candidates.get(output_key)
        if candidate is None:
            return output_key, all_outputs_match, None
        try:
            expected_prefix_length = len(pending.prefix_items or ())
            actual_messages = pending.adapter.history_items(request_body)
            prefix_matches = (
                actual_messages is not None
                and expected_prefix_length > 0
                and len(actual_messages) >= expected_prefix_length
                and canonical_digest(actual_messages[:expected_prefix_length])
                == pending.prefix_fingerprint
            )
            normalized_request = pending.adapter.normalized_tool_result_batch(
                request_body, tool_call_ids, self.output_canonicalizer
            )
            reusable = (
                normalized_request is not None
                and upstream_path == pending.upstream_path
                and self._header_fingerprint(headers) == pending.header_fingerprint
                and self._envelope_fingerprint(request_body, pending.adapter) == pending.envelope_fingerprint
                and prefix_matches
                and canonical_digest(normalized_request)
                == canonical_digest(pending.candidate_bodies[output_key])
                and all_outputs_match
            )
        except (KeyError, TypeError, ValueError):
            reusable = False
        if reusable:
            pending.accepted_outputs = outputs
            if pending.counterfactual_used:
                self.stats["counterfactual_summary_matches"] += 1
            return output_key, True, candidate
        return output_key, False, None

    async def cancel_losing_candidates(
        self, pending: _PendingToolTurn, winning_output: str
    ) -> None:
        """Cancel and account for sibling candidates as soon as a result matches."""
        losing = [
            candidate for output, candidate in pending.candidates.items()
            if output != winning_output
        ]
        for candidate in losing:
            self._record_wasted(candidate)
        if losing:
            await asyncio.gather(*(
                self.proxy._cancel_prefetch(candidate) for candidate in losing
            ), return_exceptions=True)

    async def finish_route(
        self,
        pending: _PendingToolTurn,
        *,
        hit: bool,
        output: str | None = None,
    ) -> None:
        if hit and pending.accepted_outputs is not None:
            self.remember_session_rewrite(pending, pending.accepted_outputs)
        if pending.branch_count:
            if hit:
                self.stats["speculative_hits"] += 1
            else:
                self.stats["speculative_misses"] += 1
            try:
                self.gate.record_telemetry(
                    pending.gate_tool_name or pending.call.name,
                    tool_latency_ms=pending.observed_gap_ms,
                    verified=hit,
                    prediction_latency_ms=pending.prediction_latency_ms,
                )
            except Exception:
                pass
            self.budget.record_outcome(verified=hit)
        await self.discard(pending, keep_output=output if hit else None)

    async def discard(
        self,
        pending: _PendingToolTurn,
        *,
        keep_output: str | None = None,
    ) -> None:
        if pending.finished:
            return
        pending.finished = True
        keep = pending.candidates.get(keep_output) if keep_output is not None else None
        doomed = [candidate for candidate in pending.candidates.values() if candidate is not keep]
        for candidate in doomed:
            self._record_wasted(candidate)
        if keep is not None and not keep.waste_recorded:
            self.budget.release_branches(1)
        await asyncio.gather(*(
            self.proxy._cancel_prefetch(candidate) for candidate in doomed
        ), return_exceptions=True)

    def _record_wasted(self, candidate: _PrefetchCandidate) -> None:
        if candidate.waste_recorded:
            return
        candidate.waste_recorded = True
        self.budget.record_wasted_branches(1)
        self.stats["aborted_branches"] += 1

    async def expire(self) -> None:
        now = time.perf_counter()
        ttl_expired: list[_PrefetchCandidate] = []
        for pending in self._pending.values():
            for candidate in pending.candidates.values():
                if (
                    not candidate.cancelled
                    and now - candidate.started_at >= self.proxy.prefetch_ttl_seconds
                ):
                    ttl_expired.append(candidate)
        for candidate in ttl_expired:
            self._record_wasted(candidate)
        if ttl_expired:
            await asyncio.gather(*(
                self.proxy._cancel_prefetch(candidate) for candidate in ttl_expired
            ), return_exceptions=True)

        expired = [
            key for key, pending in self._pending.items()
            if now - pending.created_at > self.pending_ttl_seconds
        ]
        for key in expired:
            await self.discard(self._pending.pop(key))

    async def close(self) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        await asyncio.gather(*(self.discard(item) for item in pending), return_exceptions=True)

    def summary(self) -> dict[str, float | int]:
        summary = dict(self.stats)
        summary["session_rewrites"] = len(self._session_rewrites)
        summary["session_history_rewrite_hits"] = self.stats["session_rewrite_hits"]
        return summary
