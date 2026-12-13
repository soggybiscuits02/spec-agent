"""Asynchronous dual-stream runtime for speculative tool execution."""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, TypeAlias

from .gate import AdaptiveSpeculationGate, GateDecision
from .memory import HistoryTransaction, SpeculativeMemory
from .verifier import AbstractStateExtractor, AbstractToolState, VerificationGate, VerificationMode

History: TypeAlias = list[dict[str, Any]]
TargetModel: TypeAlias = Callable[[History], Awaitable[Mapping[str, Any]]]
WorldModel: TypeAlias = Callable[["ToolCall", History], Awaitable[str]]
ToolExecutor: TypeAlias = Callable[["ToolCall"], Awaitable[str]]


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
    thought: Mapping[str, Any]
    prediction_latency_ms: float
    continuation_latency_ms: float


@dataclass(frozen=True)
class _SpeculationOutcome:
    history: History
    verified: bool
    tool_latency_ms: float
    prediction_latency_ms: float | None
    continuation_latency_ms: float | None
    rollback_latency_ms: float | None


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
        verifier: VerificationGate | None = None,
        semantic_verifier: Callable[[str, str], bool] | None = None,
        abstract_state_extractor: AbstractStateExtractor | None = None,
        memory: SpeculativeMemory | None = None,
        adaptive_gate: AdaptiveSpeculationGate | None = None,
    ) -> None:
        self.target_llm = target_llm
        self.world_model = speculative_world_model
        self.verification_mode = verification_mode
        self.verifier = verifier or VerificationGate()
        self.semantic_verifier = semantic_verifier
        self.abstract_state_extractor = abstract_state_extractor
        if VerificationMode(verification_mode) is VerificationMode.ABSTRACT and abstract_state_extractor is None:
            raise ValueError("abstract verification requires an abstract_state_extractor")
        self.memory = memory or SpeculativeMemory()
        self.adaptive_gate = adaptive_gate

    async def execute_step_sequential(
        self, history: History, tool_executor: ToolExecutor
    ) -> tuple[History, float]:
        """Baseline: generate call, await tool, then reason on its real output."""
        started = time.perf_counter()
        snapshot = deepcopy(history)
        call = self._tool_call(await self.target_llm(deepcopy(snapshot)))
        updated, _tool_latency_ms = await self._continue_sequential(snapshot, call, tool_executor)
        return updated, time.perf_counter() - started

    async def execute_step_speculative(
        self, history: History, tool_executor: ToolExecutor
    ) -> tuple[History, float, bool]:
        """Overlap prediction and target continuation with the real tool call.

        A predictor failure or verification miss discards the candidate and
        recomputes from the real output. Real tool and target errors propagate.
        """
        started = time.perf_counter()
        transaction = self.memory.begin(history)
        snapshot = transaction.snapshot
        call = self._tool_call(await self.target_llm(deepcopy(snapshot)))
        outcome = await self._continue_speculative(snapshot, call, tool_executor, transaction)
        return outcome.history, time.perf_counter() - started, outcome.verified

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
        call = self._tool_call(await self.target_llm(deepcopy(snapshot)))
        decision = selected_gate.evaluate(call.name)
        if not decision.should_speculate:
            updated, tool_latency_ms = await self._continue_sequential(snapshot, call, tool_executor)
            selected_gate.record_tool_latency(call.name, tool_latency_ms)
            return updated, time.perf_counter() - started, None, decision

        transaction = self.memory.begin(snapshot)
        outcome = await self._continue_speculative(snapshot, call, tool_executor, transaction)
        selected_gate.record_telemetry(
            call.name,
            tool_latency_ms=outcome.tool_latency_ms,
            verified=outcome.verified,
            prediction_latency_ms=outcome.prediction_latency_ms,
            continuation_latency_ms=outcome.continuation_latency_ms,
            rollback_latency_ms=outcome.rollback_latency_ms,
        )
        return outcome.history, time.perf_counter() - started, outcome.verified, decision

    async def _continue_sequential(
        self, snapshot: History, call: ToolCall, tool_executor: ToolExecutor
    ) -> tuple[History, float]:
        tool_started = time.perf_counter()
        real_output = await tool_executor(call)
        if not isinstance(real_output, str):
            raise TypeError("tool executor must return a string")
        tool_latency_ms = (time.perf_counter() - tool_started) * 1000
        updated = self._with_tool_result(snapshot, call, self._normalized_observation(real_output))
        thought = await self.target_llm(deepcopy(updated))
        updated.append({"role": "assistant", "content": self._content(thought)})
        return updated, tool_latency_ms

    async def _continue_speculative(
        self,
        snapshot: History,
        call: ToolCall,
        tool_executor: ToolExecutor,
        transaction: HistoryTransaction,
    ) -> _SpeculationOutcome:
        async def timed_tool() -> tuple[str, float]:
            tool_started = time.perf_counter()
            output = await tool_executor(call)
            if not isinstance(output, str):
                raise TypeError("tool executor must return a string")
            return output, (time.perf_counter() - tool_started) * 1000

        real_task = asyncio.create_task(timed_tool())
        speculation_task = asyncio.create_task(self._speculative_continuation(call, snapshot))
        try:
            done, _ = await asyncio.wait(
                {real_task, speculation_task}, return_when=asyncio.FIRST_EXCEPTION
            )
            if real_task in done and (
                real_task.cancelled() or real_task.exception() is not None
            ):
                speculation_task.cancel()
            real_result, speculative_result = await asyncio.gather(
                real_task, speculation_task, return_exceptions=True
            )
        except asyncio.CancelledError:
            real_task.cancel()
            speculation_task.cancel()
            await asyncio.gather(real_task, speculation_task, return_exceptions=True)
            self.memory.rollback(transaction)
            raise

        if isinstance(real_result, BaseException):
            self.memory.rollback(transaction)
            raise real_result

        real_output, tool_latency_ms = real_result
        actual_state: AbstractToolState | None = None
        actual_observation = real_output
        if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
            try:
                actual_state, actual_observation = self._abstract_observation(real_output)
            except Exception:
                self.memory.rollback(transaction)
                raise

        candidate: _SpeculativeCandidate | None = None
        prediction_ms: float | None = None
        continuation_ms: float | None = None
        if isinstance(speculative_result, BaseException):
            accepted = False
        else:
            candidate = speculative_result
            prediction_ms = candidate.prediction_latency_ms
            continuation_ms = candidate.continuation_latency_ms
            if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
                accepted = (
                    candidate.abstract_state is not None
                    and actual_state is not None
                    and candidate.abstract_state.equivalent_to(actual_state)
                )
            else:
                accepted = self.verifier.verify(
                    candidate.raw_output,
                    real_output,
                    mode=self.verification_mode,
                    semantic_verifier=self.semantic_verifier,
                )

        if accepted and candidate is not None:
            committed = self._with_tool_result(
                snapshot, call, candidate.normalized_observation
            )
            committed.append({"role": "assistant", "content": self._content(candidate.thought)})
            self.memory.commit(transaction)
            return _SpeculationOutcome(
                committed, True, tool_latency_ms, prediction_ms, continuation_ms, None
            )

        rollback_started = time.perf_counter()
        rollback = self.memory.rollback(transaction)
        corrected = self._with_tool_result(rollback, call, actual_observation)
        corrected_thought = await self.target_llm(deepcopy(corrected))
        corrected.append({"role": "assistant", "content": self._content(corrected_thought)})
        rollback_ms = (time.perf_counter() - rollback_started) * 1000
        return _SpeculationOutcome(
            corrected, False, tool_latency_ms, prediction_ms, continuation_ms, rollback_ms
        )

    async def _speculative_continuation(
        self, call: ToolCall, snapshot: History
    ) -> _SpeculativeCandidate:
        prediction_started = time.perf_counter()
        predicted_output = await self.world_model(call, deepcopy(snapshot))
        if not isinstance(predicted_output, str):
            raise TypeError("world model must return a string")
        prediction_ms = (time.perf_counter() - prediction_started) * 1000
        abstract_state: AbstractToolState | None = None
        normalized = predicted_output
        if VerificationMode(self.verification_mode) is VerificationMode.ABSTRACT:
            abstract_state, normalized = self._abstract_observation(predicted_output)
        speculative_history = self._with_tool_result(snapshot, call, normalized)
        continuation_started = time.perf_counter()
        thought = await self.target_llm(deepcopy(speculative_history))
        continuation_ms = (time.perf_counter() - continuation_started) * 1000
        return _SpeculativeCandidate(
            predicted_output, normalized, abstract_state, thought, prediction_ms, continuation_ms
        )

    def _abstract_observation(self, output: str) -> tuple[AbstractToolState, str]:
        assert self.abstract_state_extractor is not None
        state = self.abstract_state_extractor(output)
        if not isinstance(state, AbstractToolState):
            raise TypeError("abstract state extractor must return AbstractToolState")
        return state, state.to_observation()

    def _normalized_observation(self, output: str) -> str:
        if VerificationMode(self.verification_mode) is not VerificationMode.ABSTRACT:
            return output
        _state, observation = self._abstract_observation(output)
        return observation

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
