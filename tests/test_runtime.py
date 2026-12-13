from __future__ import annotations

import asyncio

import pytest

from spec_agent.core.engine import SpeculativeAgentEngine, ToolCall
from spec_agent.core.memory import SpeculativeMemory, TransactionState
from spec_agent.core.verifier import VerificationGate


@pytest.mark.parametrize(
    ("spec", "real", "mode", "expected"),
    [
        ("same", "same", "exact", True),
        (" same ", "same", "exact", False),
        ('{"a":1,"b":2}', '{"b":2,"a":1}', "json", True),
        ('{"a":1}', '{"a":2}', "json", False),
        ('{"a":true}', '{"a":1}', "json", False),
        ("abc", "abcdef", "prefix", True),
        ("abc", "zabc", "prefix", False),
        ("bad", "bad", "unknown", False),
    ],
)
def test_verification_modes(spec, real, mode, expected):
    assert VerificationGate.verify(spec, real, mode) is expected


def model_for(output: str):
    async def model(history):
        if history and history[-1]["role"] == "tool":
            return {"content": f"thought from {history[-1]['content']}"}
        return {"tool": "lookup", "args": {"key": "x"}}
    return model


def test_matching_prediction_commits_and_overlaps():
    async def run():
        events = []
        world_started = asyncio.Event()

        async def real_tool(call):
            events.append("real-start")
            await asyncio.wait_for(world_started.wait(), timeout=1)
            events.append("real-end")
            return "value"

        async def world(call, history):
            events.append("world-start")
            world_started.set()
            return "value"

        engine = SpeculativeAgentEngine(model_for(""), world)
        initial = [{"role": "user", "content": "go"}]
        result, elapsed, verified = await engine.execute_step_speculative(initial, real_tool)
        assert verified is True
        assert elapsed > 0
        assert events == ["real-start", "world-start", "real-end"]
        assert result[-2]["content"] == "value"
        assert result[-1]["content"] == "thought from value"
        assert initial == [{"role": "user", "content": "go"}]
    asyncio.run(run())


def test_wrong_prediction_rolls_back_then_reasons_on_real_output():
    async def run():
        async def real_tool(call):
            return "actual"
        async def world(call, history):
            return "predicted"
        engine = SpeculativeAgentEngine(model_for(""), world)
        history = [{"role": "user", "content": "go"}]
        result, _, verified = await engine.execute_step_speculative(history, real_tool)
        assert verified is False
        assert result[-2]["content"] == "actual"
        assert result[-1]["content"] == "thought from actual"
        assert history == [{"role": "user", "content": "go"}]
    asyncio.run(run())


def test_world_model_failure_falls_back_to_real_result():
    async def run():
        async def real_tool(call):
            return "actual"
        async def world(call, history):
            raise RuntimeError("predictor unavailable")
        engine = SpeculativeAgentEngine(model_for(""), world)
        result, _, verified = await engine.execute_step_speculative([], real_tool)
        assert not verified
        assert result[-2]["content"] == "actual"
    asyncio.run(run())


def test_tool_failure_propagates_and_cancels_speculation():
    async def run():
        cancelled = asyncio.Event()
        async def real_tool(call):
            raise OSError("tool failed")
        async def world(call, history):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        engine = SpeculativeAgentEngine(model_for(""), world)
        with pytest.raises(OSError, match="tool failed"):
            await engine.execute_step_speculative([], real_tool)
        assert cancelled.is_set()
    asyncio.run(run())


def test_memory_transaction_is_one_shot_and_snapshot_isolated():
    memory = SpeculativeMemory()
    history = [{"nested": {"value": 1}}]
    tx = memory.begin(history)
    history[0]["nested"]["value"] = 2
    assert tx.snapshot[0]["nested"]["value"] == 1
    rolled_back = memory.rollback(tx)
    assert rolled_back[0]["nested"]["value"] == 1
    assert tx.state is TransactionState.ROLLED_BACK
    with pytest.raises(RuntimeError):
        memory.commit(tx)


def test_semantic_verification_fails_closed_and_supports_explicit_policy():
    assert not VerificationGate.verify("alpha", "ALPHA", "semantic")
    assert VerificationGate.verify(
        "alpha", "ALPHA", "semantic", semantic_verifier=lambda guess, real: guess.lower() == real.lower()
    )
    assert not VerificationGate.verify(
        "alpha", "ALPHA", "semantic", semantic_verifier=lambda _guess, _real: 1 / 0
    )


def test_registered_subprocess_tool_executes_real_process_and_rejects_unknown():
    import sys

    from spec_agent.tools import SubprocessTool

    async def run():
        tool = SubprocessTool(
            {"print": lambda _args: (sys.executable, "-c", "print('actual subprocess')")},
            cwd=".",
        )
        output = await tool(ToolCall("print", {}))
        assert "actual subprocess" in output
        with pytest.raises(ValueError, match="unregistered tool"):
            await tool(ToolCall("arbitrary", {}))

    asyncio.run(run())


def test_observed_output_cache_uses_real_observation_keyed_by_call():
    from spec_agent.tools import ObservedOutputCache
    from spec_agent.core.engine import ToolCall

    async def run():
        cache = ObservedOutputCache()
        call = ToolCall("lookup", {"b": 2, "a": 1})
        cache.observe(call, "prior observation")
        assert await cache(ToolCall("lookup", {"a": 1, "b": 2}), []) == "prior observation"
        with pytest.raises(LookupError):
            await cache(ToolCall("different", {}), [])

    asyncio.run(run())


def test_openai_compatible_adapters_parse_calls_and_predictions():
    from types import SimpleNamespace
    from spec_agent.models.local_vllm import OpenAICompatibleTarget, OpenAICompatibleWorldModel

    class FakeCompletions:
        def __init__(self):
            self.requests = []
            self.messages = []

        async def create(self, **request):
            self.requests.append(request)
            message = self.messages.pop(0)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    async def run():
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        target = OpenAICompatibleTarget(client, "target")
        completions.messages.append(SimpleNamespace(
            tool_calls=[SimpleNamespace(function=SimpleNamespace(
                arguments='{"name":"git_head","arguments":{}}'
            ))],
            content=None,
        ))
        result = await target([{"role": "user", "content": "inspect"}])
        assert result == {"tool": "git_head", "args": {}}
        assert completions.requests[-1]["tool_choice"] == "required"

        completions.messages.append(SimpleNamespace(tool_calls=None, content="done"))
        result = await target([
            {"role": "assistant", "tool_call": {"name": "git_head", "arguments": {}}},
            {"role": "tool", "name": "git_head", "content": "abc"},
        ])
        assert result == {"content": "done"}
        assert completions.requests[-1]["tool_choice"] == "none"

        completions.messages.append(SimpleNamespace(tool_calls=None, content="abc"))
        world = OpenAICompatibleWorldModel(client, "small")
        assert await world(ToolCall("git_head", {}), []) == "abc"

    asyncio.run(run())
