"""Asynchronous dual-stream runtime for speculative tool execution."""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, TypeAlias

from .memory import SpeculativeMemory
from .verifier import VerificationGate, VerificationMode

History: TypeAlias = list[dict[str, Any]]
TargetModel: TypeAlias = Callable[[History], Awaitable[Mapping[str, Any]]]
WorldModel: TypeAlias = Callable[["ToolCall", History], Awaitable[str]]
ToolExecutor: TypeAlias = Callable[["ToolCall"], Awaitable[str]]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tool call name must not be empty")
        if not isinstance(self.arguments, dict):
            raise TypeError("tool call arguments must be a dictionary")

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": deepcopy(self.arguments)}


class SpeculativeAgentEngine:
    """Run an agent tool step sequentially or with speculative continuation.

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
        memory: SpeculativeMemory | None = None,
    ) -> None:
        self.target_llm = target_llm
        self.world_model = speculative_world_model
        self.verification_mode = verification_mode
        self.verifier = verifier or VerificationGate()
        self.semantic_verifier = semantic_verifier
        self.memory = memory or SpeculativeMemory()

    async def execute_step_sequential(self, history: History, tool_executor: ToolExecutor) -> tuple[History, float]:
        """Baseline: generate call, await tool, then reason over its real output."""
        started = time.perf_counter()
        original = deepcopy(history)
        call = self._tool_call(await self.target_llm(deepcopy(original)))
        output = await tool_executor(call)
        updated = self._with_tool_result(original, call, output)
        thought = await self.target_llm(deepcopy(updated))
        updated.append({"role": "assistant", "content": self._content(thought)})
        return updated, time.perf_counter() - started

    async def execute_step_speculative(
        self, history: History, tool_executor: ToolExecutor
    ) -> tuple[History, float, bool]:
        """Predict the tool output and overlap target reasoning with real I/O.

        On verification failure (or a speculative-model failure), reasoning is
        recomputed from the real output. Exceptions from the real tool or target
        are propagated to the caller.
        """
        started = time.perf_counter()
        transaction = self.memory.begin(history)
        snapshot = transaction.snapshot
        call = self._tool_call(await self.target_llm(deepcopy(snapshot)))

        real_task = asyncio.create_task(tool_executor(call))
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

        real_output = real_result
        if isinstance(speculative_result, BaseException):
            accepted = False
        else:
            speculative_output, speculative_thought = speculative_result
            accepted = self.verifier.verify(
                speculative_output,
                real_output,
                mode=self.verification_mode,
                semantic_verifier=self.semantic_verifier,
            )

        if accepted:
            committed = self._with_tool_result(snapshot, call, speculative_output)
            committed.append({"role": "assistant", "content": self._content(speculative_thought)})
            self.memory.commit(transaction)
            return committed, time.perf_counter() - started, True

        rollback = self.memory.rollback(transaction)
        corrected = self._with_tool_result(rollback, call, real_output)
        corrected_thought = await self.target_llm(deepcopy(corrected))
        corrected.append({"role": "assistant", "content": self._content(corrected_thought)})
        return corrected, time.perf_counter() - started, False

    async def _speculative_continuation(
        self, call: ToolCall, snapshot: History
    ) -> tuple[str, Mapping[str, Any]]:
        predicted_output = await self.world_model(call, deepcopy(snapshot))
        speculative_history = self._with_tool_result(snapshot, call, predicted_output)
        thought = await self.target_llm(deepcopy(speculative_history))
        return predicted_output, thought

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
