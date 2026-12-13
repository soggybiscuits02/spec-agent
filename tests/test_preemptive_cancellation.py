from __future__ import annotations

import asyncio

from spec_agent.core.engine import SpeculativeAgentEngine


def test_real_mismatch_cancels_inflight_candidate_before_corrected_continuation():
    async def run() -> None:
        candidate_started = asyncio.Event()
        candidate_cancelled = asyncio.Event()
        timeline: list[str] = []

        async def target(history):
            if not history or history[-1].get("role") != "tool":
                return {"tool": "inspect", "args": {}}
            observation = history[-1]["content"]
            if observation == "prediction":
                timeline.append("candidate-start")
                candidate_started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    timeline.append("candidate-cancel")
                    candidate_cancelled.set()
                    raise
            timeline.append("corrected-continuation")
            return {"content": f"used {observation}"}

        async def world(_call, _history):
            return "prediction"

        async def real_tool(_call):
            await candidate_started.wait()
            timeline.append("tool-complete")
            return "actual"

        engine = SpeculativeAgentEngine(target, world)
        history, _elapsed, verified = await engine.execute_step_speculative([], real_tool)

        assert not verified
        assert candidate_cancelled.is_set()
        assert timeline.index("candidate-cancel") < timeline.index("corrected-continuation")
        assert history[-2]["content"] == "actual"
        assert history[-1]["content"] == "used actual"

    asyncio.run(run())


def test_caller_cancellation_during_corrected_continuation_rolls_back_once():
    async def run() -> None:
        correction_started = asyncio.Event()

        async def target(history):
            if not history or history[-1].get("role") != "tool":
                return {"tool": "inspect", "args": {}}
            if history[-1]["content"] == "actual":
                correction_started.set()
                await asyncio.Event().wait()
            return {"content": "candidate"}

        async def world(_call, _history):
            return "predicted"

        async def real_tool(_call):
            return "actual"

        engine = SpeculativeAgentEngine(target, world)
        task = asyncio.create_task(engine.execute_step_speculative([], real_tool))
        await correction_started.wait()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return
        raise AssertionError("expected caller cancellation to propagate")

    asyncio.run(run())


def test_tool_wins_before_prediction_and_mismatch_never_launches_candidate():
    async def run() -> None:
        tool_done = asyncio.Event()
        continuation_inputs: list[str] = []

        async def target(history):
            if not history or history[-1].get("role") != "tool":
                return {"tool": "inspect", "args": {}}
            observation = history[-1]["content"]
            continuation_inputs.append(observation)
            return {"content": f"used {observation}"}

        async def world(_call, _history):
            await tool_done.wait()
            return "wrong-prediction"

        async def real_tool(_call):
            tool_done.set()
            return "real-output"

        engine = SpeculativeAgentEngine(target, world)
        history, _elapsed, verified = await engine.execute_step_speculative([], real_tool)

        assert not verified
        assert continuation_inputs == ["real-output"]
        assert history[-1]["content"] == "used real-output"

    asyncio.run(run())
