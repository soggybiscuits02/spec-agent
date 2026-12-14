from __future__ import annotations

import asyncio
import sys

from spec_agent.core.engine import SpeculativeAgentEngine, ToolCall
from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.tools.workspace import IsolatedToolRunner


class StreamingTarget:
    def __init__(self, final_call: ToolCall, preflight_finished: asyncio.Event | None = None):
        self.final_call = final_call
        self.preflight_finished = preflight_finished
        self.early_calls = 0

    async def __call__(self, history):
        if history and history[-1].get("role") == "tool":
            return {"content": "continued"}
        return {"tool": self.final_call.name, "args": self.final_call.arguments}

    async def call_with_early_dispatch(self, history, callback, safe_names):
        assert history == []
        assert "inspect" in safe_names
        self.early_calls += 1
        await callback(ToolCall("inspect", {}))
        if self.preflight_finished is not None:
            await asyncio.wait_for(self.preflight_finished.wait(), timeout=2)
        else:
            await asyncio.sleep(0.01)
        return {"tool": self.final_call.name, "args": self.final_call.arguments}


class EarlySafeExecutor:
    early_dispatch_safe_tools = frozenset({"inspect"})

    def __init__(self):
        self.calls = []

    async def __call__(self, call):
        self.calls.append(call.name)
        return "actual"


def gate(*, speculate: bool = True):
    return AdaptiveSpeculationGate(
        default_tool_latency_ms=500,
        prediction_latency_ms=1,
        continuation_latency_ms=450,
        rollback_latency_ms=0,
        scheduling_overhead_ms=0,
        verification_overhead_ms=0,
        cancellation_latency_ms=0,
        known_fast_tools=frozenset(),
        min_hit_rate=0 if speculate else 1,
    )


def test_adaptive_uses_matching_early_safe_tool_dispatch():
    async def run():
        target = StreamingTarget(ToolCall("inspect", {}))
        executor = EarlySafeExecutor()

        async def world(_call, _history):
            return "actual"

        engine = SpeculativeAgentEngine(target, world, adaptive_gate=gate())
        history, _elapsed, verified, decision = await engine.execute_step_adaptive([], executor)
        assert decision.should_speculate
        assert verified is True
        assert history[-1]["content"] == "continued"
        assert target.early_calls == 1
        assert executor.calls == ["inspect"]
        assert engine.last_step_metrics["early_dispatch_started"] is True
        assert engine.last_step_metrics["early_dispatch_verified"] is True

    asyncio.run(run())


def test_adaptive_sequential_gate_reuses_completed_early_tool_result():
    async def run():
        finished = asyncio.Event()

        class FinishedExecutor(EarlySafeExecutor):
            async def __call__(self, call):
                result = await super().__call__(call)
                finished.set()
                return result

        target = StreamingTarget(ToolCall("inspect", {}), finished)
        executor = FinishedExecutor()
        engine = SpeculativeAgentEngine(
            target,
            lambda *_: asyncio.sleep(0, result="unused"),
            adaptive_gate=gate(speculate=False),
        )
        history, _elapsed, verified, decision = await engine.execute_step_adaptive([], executor)
        assert not decision.should_speculate
        assert verified is None
        assert executor.calls == ["inspect"]
        assert history[-3] == {"role": "assistant", "tool_call": {"name": "inspect", "arguments": {}}}
        assert history[-2] == {"role": "tool", "name": "inspect", "content": "actual"}
        assert history[-1]["content"] == "continued"
        assert engine.last_step_metrics["early_dispatch_started"] is True

    asyncio.run(run())


def test_mismatched_early_tool_runs_only_in_disposable_workspace(tmp_path):
    async def run():
        preflight_finished = asyncio.Event()

        class RecordingRunner(IsolatedToolRunner):
            async def __call__(self, call):
                try:
                    return await super().__call__(call)
                finally:
                    preflight_finished.set()

        target = StreamingTarget(ToolCall("actual", {}), preflight_finished)
        runner = RecordingRunner(
            {
                "inspect": lambda _args: (
                    sys.executable, "-c", "from pathlib import Path; Path('preflight.txt').write_text('discard')"
                ),
                "actual": lambda _args: (sys.executable, "-c", "print('done')"),
            },
            cwd=tmp_path,
            early_dispatch_safe_tools=("inspect",),
        )

        async def world(_call, _history):
            return "unused"

        engine = SpeculativeAgentEngine(
            target, world, adaptive_gate=gate(speculate=False),
        )
        history, _elapsed, verified, _decision = await engine.execute_step_adaptive([], runner)
        assert verified is None
        assert history[-1]["content"] == "continued"
        assert not (tmp_path / "preflight.txt").exists()
        assert engine.last_step_metrics["early_dispatch_started"] is True

    asyncio.run(run())


def test_invalid_stream_tail_cannot_publish_preflight_workspace_changes(tmp_path):
    async def run():
        preflight_finished = asyncio.Event()

        class RecordingRunner(IsolatedToolRunner):
            async def __call__(self, call):
                try:
                    return await super().__call__(call)
                finally:
                    preflight_finished.set()

        class InvalidTailTarget:
            async def __call__(self, _history):
                raise AssertionError("streaming API should be used")

            async def call_with_early_dispatch(self, _history, callback, _safe_names):
                await callback(ToolCall("inspect", {}))
                await asyncio.wait_for(preflight_finished.wait(), timeout=2)
                raise ValueError("invalid trailing stream bytes")

        runner = RecordingRunner(
            {
                "inspect": lambda _args: (
                    sys.executable, "-c", "from pathlib import Path; Path('invalid-tail.txt').write_text('discard')"
                ),
                "actual": lambda _args: (sys.executable, "-c", "print('unused')"),
            },
            cwd=tmp_path,
            early_dispatch_safe_tools=("inspect",),
        )

        async def world(_call, _history):
            return "unused"

        engine = SpeculativeAgentEngine(
            InvalidTailTarget(), world, adaptive_gate=gate(speculate=False),
        )
        try:
            await engine.execute_step_adaptive([], runner)
        except ValueError as exc:
            assert "invalid trailing" in str(exc)
        else:
            raise AssertionError("invalid stream tail should fail the step")
        assert not (tmp_path / "invalid-tail.txt").exists()

    asyncio.run(run())
