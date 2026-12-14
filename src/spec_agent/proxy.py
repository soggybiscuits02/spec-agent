"""Bounded HTTP/1.1 proxy with conservative OpenAI/Anthropic turn-ahead.

The proxy forwards configured Chat Completions, Anthropic Messages, or stateless
OpenAI Responses endpoints and preserves upstream response bytes while streaming
with backpressure. It never executes tools; it may learn tool outcomes and prefetch a
continuation, serving it only after exact request, prefix, ID, and output checks.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import ipaddress
import json
import re
import ssl
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from spec_agent.core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint
from spec_agent.core.budget import EpisodeBudgetController
from spec_agent.core.calibration import CalibrationAuditor
from spec_agent.core.gate import AdaptiveSpeculationGate, GateDecision
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.models.lifecycle import BackendLifecycleHook
from spec_agent.proxy_buffer import InFlightSSEBuffer
from spec_agent.tools.canonicalize import canonicalize_pytest_output
from spec_agent.proxy_formats import FORMATS_BY_PATH, WireFormatAdapter
from spec_agent.workspace_state import workspace_bayesian_state_path
from spec_agent.proxy_turn import (
    ContextualToolCall,
    ObservedToolBatch,
    ObservedToolTurn,
    canonical_digest,
    strict_json_loads,
)

_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_CHUNK_SIZE = re.compile(rb"^[0-9A-Fa-f]+$")


def _is_loopback_host(value: str) -> bool:
    if value.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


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
        enable_session_rewrites: bool = True,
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
        self.enable_session_rewrites = bool(enable_session_rewrites)
        self._session_rewrites: OrderedDict[
            tuple[str, str, tuple[str, ...], str], tuple[str, ...]
        ] = OrderedDict()
        self._session_context = f"process:{uuid.uuid4().hex}"
        self.model = bayesian_model or proxy._make_bayesian_model()
        self.gate = adaptive_gate or AdaptiveSpeculationGate(known_fast_tools=frozenset())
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

    def _context_key(self, headers: list[tuple[str, str]]) -> str | None:
        value = self._header_value(headers, _WORKSPACE_DIGEST_HEADER)
        if value is None:
            fingerprint = self.proxy.workspace_fingerprint
            if fingerprint is None:
                return self._session_context
            digest = fingerprint(None)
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
        if not same_auth and len(matches) == 1:
            key, pending = matches[0]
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
        if not raw_calls or len(raw_calls) != len(tool_call_ids) or len(set(tool_call_ids)) != len(tool_call_ids):
            return
        context = self._context_key(headers)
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
            predicted_outputs = tuple(prediction.output for prediction in call_predictions if prediction is not None)
            candidate_output_key = canonical_digest(list(predicted_outputs))
            joint_lcb = self._frechet_joint_lcb(
                tuple(float(bound) for bound in call_lower_bounds if bound is not None)
            )
            joint_prediction = OutcomePrediction(candidate_output_key, joint_lcb)
            predictions = [joint_prediction]
            try:
                decision = self.gate.choose_branch_width(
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
                decision = self.gate.choose_branch_width(
                    calls[0].name,
                    predictions,
                    max_branches=self.max_speculative_branches,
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
            prediction = pending.selected_predictions[0]
            candidate_body = pending.candidate_bodies[pending.candidate_output_key]
            pending.candidates[pending.candidate_output_key] = self.proxy._start_prefetch(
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
        observed_by_id = {
            call_id: self.output_canonicalizer(observations[call_id])
            for call_id in tool_call_ids if call_id in observations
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
                self.model.observe(call, output)
            except Exception:
                pass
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
                prediction is not None and output == prediction.output
                for prediction, output in zip(predictions, outputs)
            )
            output_key = canonical_digest(list(outputs))
        else:
            output = outputs[0]
            all_outputs_match = output in {item.output for item in pending.predictions}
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
            return output_key, True, candidate
        return output_key, False, None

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


class OpenAIChatCompletionsProxy:
    """Loopback-first proxy for OpenAI Chat Completions and Anthropic Messages.

In addition to transparent pass-through, the proxy can learn strict,
single-function-tool turns and prefetch one likely continuation. It never
invokes the tool and serves a candidate only when the complete follow-up
request, preceding input prefix, ordered tool-call IDs, and every tool output match.
    Unsupported or mismatched cases use the real upstream request.

    ``upstream_base_url`` is an origin plus optional API prefix, e.g.
    ``https://api.openai.com/v1``. The accepted local paths are
    ``/v1/chat/completions``, ``/chat/completions``, ``/v1/messages``,
    ``/messages``, ``/v1/responses``, and ``/responses``; the configured upstream
    prefix is retained. Stateful Responses continuation requests are pass-through-only. Redirects with
    a ``Location`` are rejected. Request bodies and speculative SSE buffering
    have explicit size bounds; response bodies stream with backpressure.
    """

    def __init__(
        self,
        upstream_base_url: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_request_bytes: int = 16 * 1024 * 1024,
        max_header_bytes: int = 32 * 1024,
        header_timeout_seconds: float = 15.0,
        idle_timeout_seconds: float = 90.0,
        prefetch_ready_timeout_seconds: float = 0.25,
        max_concurrent_requests: int = 32,
        max_concurrent_prefetches: int = 8,
        max_prefetch_buffer_bytes: int = 2 * 1024 * 1024,
        max_speculative_branches: int = 1,
        max_speculative_completion_tokens: int = 512,
        max_pending_turns: int = 32,
        pending_ttl_seconds: float = 120.0,
        prefetch_ttl_ms: int = 10_000,
        max_session_rewrites: int = 512,
        parallel_safe_tools: set[str] | frozenset[str] | None = None,
        max_parallel_tools: int = 4,
        parallel_failure_delta: float = 0.05,
        output_canonicalizer: Callable[[str], str] = canonicalize_pytest_output,
        enable_session_rewrites: bool = True,
        workspace_root: str | None = None,
        bayesian_state_file: str | None = None,
        enabled_protocols: set[str] | frozenset[str] | None = None,
        adaptive_gate: AdaptiveSpeculationGate | None = None,
        bayesian_model: Any | None = None,
        calibration_auditor: CalibrationAuditor | None = None,
        episode_budget_controller: EpisodeBudgetController | None = None,
        backend_lifecycle_hook: BackendLifecycleHook | None = None,
    ) -> None:
        parsed = urlsplit(upstream_base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("upstream_base_url must be an http(s) origin and optional path prefix")
        if parsed.path and ("?" in parsed.path or "#" in parsed.path):
            raise ValueError("invalid upstream path prefix")
        try:
            upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("invalid upstream port") from exc
        if not 1 <= upstream_port <= 65535:
            raise ValueError("upstream port must be between 1 and 65535")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be an integer between 0 and 65535")
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be a positive integer")
        if type(max_header_bytes) is not int or max_header_bytes < 1024:
            raise ValueError("max_header_bytes must be at least 1024")
        if type(max_concurrent_requests) is not int or max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be a positive integer")
        if type(max_concurrent_prefetches) is not int or max_concurrent_prefetches < 1:
            raise ValueError("max_concurrent_prefetches must be a positive integer")
        if type(max_prefetch_buffer_bytes) is not int or max_prefetch_buffer_bytes < 1:
            raise ValueError("max_prefetch_buffer_bytes must be a positive integer")
        if type(prefetch_ttl_ms) is not int or prefetch_ttl_ms < 1:
            raise ValueError("prefetch_ttl_ms must be a positive integer")
        if type(max_session_rewrites) is not int or max_session_rewrites < 1:
            raise ValueError("max_session_rewrites must be a positive integer")
        if type(max_parallel_tools) is not int or not 2 <= max_parallel_tools <= 16:
            raise ValueError("max_parallel_tools must be between 2 and 16")
        if not 0 < parallel_failure_delta < 1:
            raise ValueError("parallel_failure_delta must be between zero and one")
        safe_tools = frozenset() if parallel_safe_tools is None else frozenset(parallel_safe_tools)
        if any(not isinstance(name, str) or not name.strip() for name in safe_tools):
            raise ValueError("parallel_safe_tools must contain non-empty tool names")
        if bayesian_state_file is not None and workspace_root is None:
            raise ValueError("bayesian_state_file requires workspace_root for context isolation")
        resolved_workspace = None
        resolved_state_file = None
        if workspace_root is not None:
            resolved_workspace = Path(workspace_root).expanduser().resolve()
            if not resolved_workspace.is_dir():
                raise ValueError("workspace_root must be an existing directory")
            resolved_state_file = workspace_bayesian_state_path(
                resolved_workspace, bayesian_state_file
            )
        protocols = frozenset({"openai", "anthropic"} if enabled_protocols is None else enabled_protocols)
        if not protocols or not protocols <= {"openai", "anthropic"}:
            raise ValueError("enabled_protocols must be a non-empty subset of openai and anthropic")
        if not 0 < header_timeout_seconds < float("inf"):
            raise ValueError("header_timeout_seconds must be finite and positive")
        if not 0 < idle_timeout_seconds < float("inf"):
            raise ValueError("idle_timeout_seconds must be finite and positive")
        if not 0 < prefetch_ready_timeout_seconds < float("inf"):
            raise ValueError("prefetch_ready_timeout_seconds must be finite and positive")
        if not host or "\r" in host or "\n" in host or not _is_loopback_host(host):
            raise ValueError("proxy host must be a loopback address")
        if parsed.scheme == "http" and not _is_loopback_host(parsed.hostname):
            raise ValueError("non-loopback upstream URLs must use HTTPS")

        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.upstream_scheme = parsed.scheme
        self.upstream_hostname = parsed.hostname
        self.upstream_port = upstream_port
        self.upstream_host_header = parsed.netloc
        self.upstream_prefix = parsed.path.rstrip("/")
        self.host = host
        self.port = port
        self.max_request_bytes = max_request_bytes
        self.max_header_bytes = max_header_bytes
        self.header_timeout_seconds = float(header_timeout_seconds)
        self.idle_timeout_seconds = float(idle_timeout_seconds)
        self.prefetch_ready_timeout_seconds = float(prefetch_ready_timeout_seconds)
        self.max_concurrent_requests = max_concurrent_requests
        self.max_concurrent_prefetches = max_concurrent_prefetches
        self.max_prefetch_buffer_bytes = max_prefetch_buffer_bytes
        self.prefetch_ttl_seconds = prefetch_ttl_ms / 1000.0
        self.enabled_protocols = protocols
        self.parallel_safe_tools = safe_tools
        self.max_parallel_tools = max_parallel_tools
        self.parallel_failure_delta = parallel_failure_delta
        self.workspace_root = resolved_workspace
        self.bayesian_state_file = resolved_state_file
        self.workspace_fingerprint = (
            GitWorkspaceFingerprint(resolved_workspace) if resolved_workspace is not None else None
        )
        self.output_canonicalizer = output_canonicalizer
        self.backend_lifecycle_hook = backend_lifecycle_hook
        self._active_prefetches = 0
        self._prefetch_tasks: set[asyncio.Task[None]] = set()
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._server: asyncio.AbstractServer | None = None
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._janitor_task: asyncio.Task[None] | None = None
        self._tls_context = ssl.create_default_context() if parsed.scheme == "https" else None
        self.coordinator = TurnAheadProxyCoordinator(
            self,
            adaptive_gate=adaptive_gate,
            bayesian_model=bayesian_model,
            calibration_auditor=calibration_auditor,
            episode_budget_controller=episode_budget_controller,
            max_speculative_branches=max_speculative_branches,
            max_speculative_completion_tokens=max_speculative_completion_tokens,
            max_pending_turns=max_pending_turns,
            pending_ttl_seconds=pending_ttl_seconds,
            max_session_rewrites=max_session_rewrites,
            parallel_safe_tools=self.parallel_safe_tools,
            max_parallel_tools=self.max_parallel_tools,
            parallel_failure_delta=self.parallel_failure_delta,
            output_canonicalizer=output_canonicalizer,
            enable_session_rewrites=enable_session_rewrites,
        )

    @property
    def sockets(self):
        return self._server.sockets if self._server is not None else ()

    @property
    def bound_port(self) -> int:
        if not self.sockets:
            raise RuntimeError("proxy is not running")
        return int(self.sockets[0].getsockname()[1])

    async def start(self) -> "OpenAIChatCompletionsProxy":
        if self._server is not None:
            raise RuntimeError("proxy is already running")
        self._server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
            limit=max(8192, self.max_header_bytes + 1),
        )
        self._janitor_task = asyncio.create_task(self._janitor())
        return self

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._janitor_task is not None:
            self._janitor_task.cancel()
            await asyncio.gather(self._janitor_task, return_exceptions=True)
            self._janitor_task = None
        await self.coordinator.close()
        prefetches = [task for task in self._prefetch_tasks if not task.done()]
        for task in prefetches:
            task.cancel()
        if prefetches:
            await asyncio.gather(*prefetches, return_exceptions=True)
        current = asyncio.current_task()
        clients = [task for task in self._client_tasks if task is not current and not task.done()]
        for task in clients:
            task.cancel()
        if clients:
            await asyncio.gather(*clients, return_exceptions=True)

    async def _janitor(self) -> None:
        try:
            while True:
                interval = min(
                    1.0,
                    max(0.01, self.prefetch_ttl_seconds / 4),
                    max(0.01, self.coordinator.pending_ttl_seconds / 4),
                )
                await asyncio.sleep(interval)
                await self.coordinator.expire()
        except asyncio.CancelledError:
            raise

    def _make_bayesian_model(self) -> BayesianOutcomeModel:
        return BayesianOutcomeModel(
            lambda call: call.context_key,
            canonicalize=self.output_canonicalizer,
            persistence_path=self.bayesian_state_file,
            workspace_fingerprint=(
                (lambda: self.workspace_fingerprint(None))
                if self.workspace_fingerprint is not None
                else None
            ),
        )

    async def _handle_client(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        current = asyncio.current_task()
        if current is not None:
            self._client_tasks.add(current)
        upstream_writer: asyncio.StreamWriter | None = None
        acquired = False
        response_started = False
        try:
            request_line, headers = await self._read_head(client_reader)
            method, target, version = self._parse_request_line(request_line)
            if version not in {"HTTP/1.0", "HTTP/1.1"}:
                await self._reply(client_writer, 505, {"error": "HTTP version not supported"})
                return
            if method != "POST":
                await self._reply(client_writer, 405, {"error": "method not allowed"})
                return
            route = self._upstream_route(target)
            if route is None:
                await self._reply(client_writer, 404, {"error": "unsupported endpoint"})
                return
            upstream_path, adapter = route
            if self._semaphore.locked():
                await self._reply(client_writer, 429, {"error": "proxy capacity exhausted"})
                return
            auth_headers = [name for name, _ in headers if name.lower() == "authorization"]
            if len(auth_headers) > 1:
                raise ValueError("duplicate authorization header")
            body_length = self._content_length(headers)
            if body_length > self.max_request_bytes:
                await self._reply(client_writer, 413, {"error": "payload too large"})
                return
            if any(name.lower() == "expect" for name, _ in headers):
                await self._reply(client_writer, 417, {"error": "expectation unsupported"})
                return

            await self._semaphore.acquire()
            acquired = True
            body = await asyncio.wait_for(
                client_reader.readexactly(body_length), timeout=self.header_timeout_seconds
            ) if body_length else b""
            request_body = None
            if any(
                name.lower() == "content-type" and value.split(";", 1)[0].strip().lower() == "application/json"
                for name, value in headers
            ):
                try:
                    parsed = strict_json_loads(body)
                    request_body = parsed if isinstance(parsed, dict) else None
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    request_body = None

            if self.coordinator.rewrite_session_history(request_body, headers, adapter):
                body = json.dumps(
                    request_body, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False,
                ).encode("utf-8")

            pending = self.coordinator.take_pending(request_body, headers, adapter)
            if pending is not None:
                output, _prediction_hit, candidate = await self.coordinator.observe_tool_result(
                    pending, request_body, headers, upstream_path, time.perf_counter()
                )
                if candidate is not None and output is not None:
                    served, started = await self._serve_prefetch(candidate, client_writer)
                    if started:
                        response_started = True
                        await self.coordinator.finish_route(
                            pending, hit=served, output=output if served else None
                        )
                        return
                    if served:
                        await self.coordinator.finish_route(pending, hit=True, output=output)
                        return
                await self.coordinator.finish_route(pending, hit=False)

            upstream_reader, upstream_writer = await self._open_upstream(
                upstream_path, headers, body
            )
            status_line, response_headers = await self._read_head(upstream_reader)
            status, reason = self._parse_response_line(status_line)
            if 100 <= status < 200:
                await self._reply(client_writer, 502, {"error": "unsupported upstream response"})
                return
            self._validate_response_framing(response_headers)
            if status in {301, 302, 303, 307, 308} and any(
                name.lower() == "location" for name, _ in response_headers
            ):
                await self._reply(client_writer, 502, {"error": "upstream redirects unsupported"})
                return
            self._write_downstream_response(client_writer, status, reason, response_headers)
            response_started = True
            await client_writer.drain()

            observer = None
            if status == 200 and request_body is not None:
                observer = adapter.observer(
                    stream_requested=request_body.get("stream") is True
                )
            await self._relay_response_body(
                upstream_reader,
                client_writer,
                status,
                response_headers,
                body_observer=observer,
            )
            if observer is not None:
                content_type = next(
                    (value for name, value in response_headers if name.lower() == "content-type"),
                    "",
                )
                observed = observer.finish(content_type)
                await self.coordinator.register_assistant_turn(
                    request_body, headers, upstream_path, adapter, observed
                )
        except asyncio.IncompleteReadError:
            if not response_started:
                await self._reply(client_writer, 400, {"error": "incomplete request"})
        except asyncio.TimeoutError:
            if not response_started:
                await self._reply(client_writer, 504, {"error": "upstream or request timeout"})
        except (ConnectionError, BrokenPipeError):
            pass
        except ValueError:
            if not response_started:
                await self._reply(client_writer, 400, {"error": "bad request"})
        except asyncio.CancelledError:
            raise
        except Exception:
            if not response_started:
                await self._reply(client_writer, 502, {"error": "upstream unavailable"})
        finally:
            if acquired:
                self._semaphore.release()
            if upstream_writer is not None:
                upstream_writer.close()
                try:
                    await upstream_writer.wait_closed()
                except (ConnectionError, BrokenPipeError, ssl.SSLError):
                    pass
            client_writer.close()
            try:
                await client_writer.wait_closed()
            except (ConnectionError, BrokenPipeError):
                pass
            if current is not None:
                self._client_tasks.discard(current)

    async def _open_upstream(
        self, path: str, headers: list[tuple[str, str]], body: bytes
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                self.upstream_hostname,
                self.upstream_port,
                ssl=self._tls_context,
                server_hostname=self.upstream_hostname if self._tls_context else None,
                limit=max(8192, self.max_header_bytes + 1),
            ),
            timeout=self.header_timeout_seconds,
        )
        self._write_upstream_request(writer, path, headers, body)
        await asyncio.wait_for(writer.drain(), timeout=self.header_timeout_seconds)
        return reader, writer

    def _start_prefetch(
        self,
        pending: _PendingToolTurn,
        prediction: OutcomePrediction,
        request_body: dict[str, Any],
    ) -> _PrefetchCandidate:
        loop = asyncio.get_running_loop()
        candidate = _PrefetchCandidate(
            prediction=prediction,
            buffer=InFlightSSEBuffer(max_buffer_bytes=self.max_prefetch_buffer_bytes),
            headers_future=loop.create_future(),
            started_at=time.perf_counter(),
        )
        self._active_prefetches += 1
        candidate.task = asyncio.create_task(
            self._run_prefetch(candidate, pending, request_body)
        )
        self._prefetch_tasks.add(candidate.task)
        candidate.task.add_done_callback(self._prefetch_tasks.discard)
        return candidate

    async def _run_prefetch(
        self,
        candidate: _PrefetchCandidate,
        pending: _PendingToolTurn,
        request_body: dict[str, Any],
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            body = json.dumps(
                request_body, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
            reader, upstream_writer = await self._open_upstream(
                pending.upstream_path, pending.request_headers, body
            )
            status_line, headers = await self._read_head(reader)
            status, reason = self._parse_response_line(status_line)
            self._validate_response_framing(headers)
            content_type = next(
                (value for name, value in headers if name.lower() == "content-type"), ""
            )
            if status != 200 or "text/event-stream" not in content_type.lower():
                if not candidate.headers_future.done():
                    candidate.headers_future.set_result(None)
                await candidate.buffer.fail(RuntimeError("candidate response unavailable"))
                return
            candidate.request_id = next(
                (value for name, value in headers if name.lower() == "x-request-id"), None
            )
            if not candidate.headers_future.done():
                candidate.headers_future.set_result((status, reason, headers))
            await self._relay_response_body(
                reader, None, status, headers, body_buffer=candidate.buffer
            )
            await candidate.buffer.finish()
        except asyncio.CancelledError:
            if not candidate.headers_future.done():
                candidate.headers_future.set_result(None)
            await candidate.buffer.fail(RuntimeError("candidate cancelled"))
            raise
        except Exception:
            if not candidate.headers_future.done():
                candidate.headers_future.set_result(None)
            await candidate.buffer.fail(RuntimeError("candidate upstream failed"))
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
                try:
                    await upstream_writer.wait_closed()
                except (ConnectionError, BrokenPipeError, ssl.SSLError):
                    pass
            self._release_prefetch_slot(candidate)

    def _release_prefetch_slot(self, candidate: _PrefetchCandidate) -> None:
        if not candidate.slot_released:
            candidate.slot_released = True
            self._active_prefetches = max(0, self._active_prefetches - 1)

    async def _cancel_prefetch(self, candidate: _PrefetchCandidate) -> None:
        if candidate.cancelled:
            return
        candidate.cancelled = True
        task = candidate.task
        was_running = task is not None and task is not asyncio.current_task() and not task.done()
        if was_running:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._release_prefetch_slot(candidate)
        if not candidate.headers_future.done():
            candidate.headers_future.set_result(None)
        await candidate.buffer.abort()
        hook = self.backend_lifecycle_hook
        if was_running and hook is not None and candidate.request_id:
            try:
                await asyncio.wait_for(
                    hook.on_preemptive_abort(candidate.request_id), timeout=2.0
                )
            except Exception:
                pass

    async def _serve_prefetch(
        self, candidate: _PrefetchCandidate, client_writer: asyncio.StreamWriter
    ) -> tuple[bool, bool]:
        """Return (served_as_candidate, response_headers_started)."""
        started = False
        try:
            response = await asyncio.wait_for(
                asyncio.shield(candidate.headers_future), timeout=self.prefetch_ready_timeout_seconds
            )
            if response is None:
                return False, False
            status, reason, headers = response
            if candidate.buffer.first_byte_at is not None:
                lead_ms = max(0.0, (time.perf_counter() - candidate.buffer.first_byte_at) * 1000)
                self.coordinator.stats["prefetch_ready_lead_ms"] += lead_ms
                self.coordinator.stats["prefetch_ready_lead_samples"] += 1
            iterator = candidate.buffer.iter_chunks()
            try:
                first_chunk = await asyncio.wait_for(
                    iterator.__anext__(), timeout=self.prefetch_ready_timeout_seconds
                )
            except StopAsyncIteration:
                return False, False
            if candidate.buffer.error is not None:
                return False, False
            self._write_downstream_response(client_writer, status, reason, headers)
            started = True
            await client_writer.drain()
            if first_chunk is not None:
                client_writer.write(first_chunk)
                await client_writer.drain()
                async for chunk in iterator:
                    client_writer.write(chunk)
                    await client_writer.drain()
            return True, True
        except Exception:
            return False, started

    async def _read_head(
        self, reader: asyncio.StreamReader
    ) -> tuple[bytes, list[tuple[str, str]]]:
        deadline = asyncio.get_running_loop().time() + self.header_timeout_seconds

        async def read_line() -> bytes:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            return await asyncio.wait_for(reader.readline(), timeout=remaining)

        line = await read_line()
        if not line.endswith(b"\n") or len(line) > 8192:
            raise ValueError("invalid start line")
        headers: list[tuple[str, str]] = []
        total = len(line)
        while True:
            raw = await read_line()
            total += len(raw)
            if total > self.max_header_bytes or not raw.endswith(b"\n"):
                raise ValueError("headers too large or incomplete")
            if raw in (b"\r\n", b"\n"):
                return line, headers
            try:
                name, value = raw.rstrip(b"\r\n").decode("latin-1").split(":", 1)
            except ValueError as exc:
                raise ValueError("malformed header") from exc
            name = name.strip()
            value = value.strip(" \t")
            if not _HEADER_NAME.fullmatch(name):
                raise ValueError("invalid header name")
            if any(ord(char) < 32 and char != "\t" or ord(char) == 127 for char in value):
                raise ValueError("invalid header value")
            headers.append((name, value))

    @staticmethod
    def _parse_request_line(line: bytes) -> tuple[str, str, str]:
        try:
            pieces = line.rstrip(b"\r\n").decode("ascii").split(" ")
        except UnicodeDecodeError as exc:
            raise ValueError("non-ASCII request line") from exc
        if len(pieces) != 3 or any(not piece for piece in pieces):
            raise ValueError("malformed request line")
        method, target, version = pieces
        return method.upper(), target, version

    @staticmethod
    def _content_length(headers: list[tuple[str, str]]) -> int:
        values = [value for name, value in headers if name.lower() == "content-length"]
        if any(name.lower() == "transfer-encoding" for name, _ in headers):
            raise ValueError("transfer encoding unsupported")
        if len(values) > 1:
            raise ValueError("duplicate content length")
        if not values:
            return 0
        value = values[0]
        if not value.isascii() or not value.isdecimal() or len(value) > 20:
            raise ValueError("invalid content length")
        return int(value)

    def _upstream_route(
        self, target: str
    ) -> tuple[str, WireFormatAdapter] | None:
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or parsed.fragment or not parsed.path.startswith("/"):
            return None
        adapter = None
        suffix = None
        for endpoint, candidate_adapter in FORMATS_BY_PATH.items():
            if candidate_adapter.protocol_name not in self.enabled_protocols:
                continue
            if parsed.path in {endpoint, f"/v1{endpoint}"}:
                suffix, adapter = endpoint, candidate_adapter
                break
        if suffix is None or adapter is None:
            return None
        path = f"{self.upstream_prefix}{suffix}" or suffix
        return (f"{path}?{parsed.query}" if parsed.query else path), adapter

    def _write_upstream_request(
        self,
        writer: asyncio.StreamWriter,
        path: str,
        headers: list[tuple[str, str]],
        body: bytes,
    ) -> None:
        connection_tokens = {
            token.strip().lower()
            for name, value in headers if name.lower() == "connection"
            for token in value.split(",") if token.strip()
        }
        lines = [f"POST {path} HTTP/1.1\r\n"]
        for name, value in headers:
            lower = name.lower()
            if lower in _HOP_BY_HOP or lower in connection_tokens or lower in {
                "host", "content-length", "transfer-encoding", "expect", "trailer",
                _WORKSPACE_DIGEST_HEADER,
            }:
                continue
            lines.append(f"{name}: {value}\r\n")
        lines.append(f"Host: {self.upstream_host_header}\r\n")
        lines.append(f"Content-Length: {len(body)}\r\n")
        lines.append("Connection: close\r\n\r\n")
        writer.write("".join(lines).encode("latin-1") + body)

    @staticmethod
    def _parse_response_line(line: bytes) -> tuple[int, str]:
        try:
            parts = line.rstrip(b"\r\n").decode("latin-1").split(" ", 2)
            if len(parts) < 2 or parts[0] not in {"HTTP/1.0", "HTTP/1.1"}:
                raise ValueError("malformed upstream status line")
            status = int(parts[1])
            if not 100 <= status <= 599:
                raise ValueError("invalid upstream status")
            reason = parts[2] if len(parts) == 3 else HTTPStatus(status).phrase
            if any(ord(char) < 32 and char != "\t" or ord(char) == 127 for char in reason):
                raise ValueError("invalid upstream reason phrase")
            return status, reason
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("malformed upstream response") from exc

    @staticmethod
    def _write_downstream_response(
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        headers: list[tuple[str, str]],
    ) -> None:
        connection_tokens = {
            token.strip().lower()
            for name, value in headers if name.lower() == "connection"
            for token in value.split(",") if token.strip()
        }
        lines = [f"HTTP/1.1 {status} {reason}\r\n"]
        for name, value in headers:
            lower = name.lower()
            if lower in _HOP_BY_HOP or lower in connection_tokens:
                continue
            lines.append(f"{name}: {value}\r\n")
        lines.append("Connection: close\r\n\r\n")
        writer.write("".join(lines).encode("latin-1"))

    @staticmethod
    def _validate_response_framing(headers: list[tuple[str, str]]) -> None:
        encodings = [value for name, value in headers if name.lower() == "transfer-encoding"]
        lengths = [value for name, value in headers if name.lower() == "content-length"]
        if encodings and lengths:
            raise ValueError("upstream sent conflicting message framing")
        if len(lengths) > 1:
            raise ValueError("duplicate upstream content length")
        if lengths and (not lengths[0].isascii() or not lengths[0].isdecimal()):
            raise ValueError("invalid upstream content length")
        if encodings:
            tokens = [token.strip().lower() for value in encodings for token in value.split(",")]
            if not tokens or tokens[-1] != "chunked":
                raise ValueError("unsupported upstream transfer encoding")

    async def _emit_body_bytes(
        self,
        client_writer: asyncio.StreamWriter | None,
        body_buffer: InFlightSSEBuffer | None,
        data: bytes,
    ) -> None:
        if body_buffer is not None:
            await body_buffer.feed(data)
        elif client_writer is not None:
            client_writer.write(data)
            await asyncio.wait_for(client_writer.drain(), timeout=self.idle_timeout_seconds)
        else:
            raise RuntimeError("response body has no sink")

    async def _relay_response_body(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter | None,
        status: int,
        headers: list[tuple[str, str]],
        *,
        body_buffer: InFlightSSEBuffer | None = None,
        body_observer: Any | None = None,
    ) -> None:
        if status in {204, 304}:
            return
        transfer_encodings = [
            token.strip().lower()
            for name, value in headers if name.lower() == "transfer-encoding"
            for token in value.split(",") if token.strip()
        ]
        lengths = [value for name, value in headers if name.lower() == "content-length"]
        if transfer_encodings:
            if transfer_encodings[-1] != "chunked":
                raise ValueError("unsupported upstream transfer encoding")
            await self._relay_chunked(
                upstream_reader, client_writer, body_buffer=body_buffer,
                body_observer=body_observer,
            )
            return
        if lengths:
            remaining: int | None = int(lengths[0])
        else:
            remaining = None
        while remaining is None or remaining > 0:
            size = 64 * 1024 if remaining is None else min(64 * 1024, remaining)
            chunk = await asyncio.wait_for(
                upstream_reader.read(size), timeout=self.idle_timeout_seconds
            )
            if not chunk:
                if remaining is not None and remaining > 0:
                    raise asyncio.IncompleteReadError(b"", remaining)
                break
            if remaining is not None:
                remaining -= len(chunk)
            if body_observer is not None:
                body_observer.feed(chunk)
            await self._emit_body_bytes(client_writer, body_buffer, chunk)

    async def _relay_chunked(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter | None,
        *,
        body_buffer: InFlightSSEBuffer | None = None,
        body_observer: Any | None = None,
    ) -> None:
        trailer_bytes = 0
        while True:
            line = await asyncio.wait_for(
                upstream_reader.readline(), timeout=self.idle_timeout_seconds
            )
            if len(line) > 8192 or not line.endswith(b"\r\n"):
                raise ValueError("malformed chunk size")
            try:
                size_text = line[:-2].split(b";", 1)[0]
                if not _CHUNK_SIZE.fullmatch(size_text):
                    raise ValueError("invalid chunk size")
                size = int(size_text, 16)
            except ValueError as exc:
                raise ValueError("invalid chunk size") from exc
            await self._emit_body_bytes(client_writer, body_buffer, line)
            if size == 0:
                while True:
                    trailer = await asyncio.wait_for(
                        upstream_reader.readline(), timeout=self.idle_timeout_seconds
                    )
                    trailer_bytes += len(trailer)
                    if trailer_bytes > self.max_header_bytes or not trailer.endswith(b"\r\n"):
                        raise ValueError("malformed chunk trailers")
                    await self._emit_body_bytes(client_writer, body_buffer, trailer)
                    if trailer == b"\r\n":
                        return
            else:
                remaining = size
                while remaining:
                    piece = await asyncio.wait_for(
                        upstream_reader.readexactly(min(remaining, 64 * 1024)),
                        timeout=self.idle_timeout_seconds,
                    )
                    remaining -= len(piece)
                    if body_observer is not None:
                        body_observer.feed(piece)
                    await self._emit_body_bytes(client_writer, body_buffer, piece)
                terminator = await asyncio.wait_for(
                    upstream_reader.readexactly(2), timeout=self.idle_timeout_seconds
                )
                if terminator != b"\r\n":
                    raise ValueError("malformed chunk terminator")
                await self._emit_body_bytes(client_writer, body_buffer, terminator)

    @staticmethod
    async def _reply(
        writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]
    ) -> None:
        phrase = HTTPStatus(status).phrase
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        response = (
            f"HTTP/1.1 {status} {phrase}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\nCache-Control: no-store\r\n\r\n"
        ).encode("ascii") + body
        writer.write(response)
        await writer.drain()
