from __future__ import annotations

import asyncio

import pytest

from spec_agent.core.controller import TurnSpeculationController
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
        ("", "any output", "prefix", False),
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


def test_engine_uses_injected_shared_turn_controller_verifier():
    class RecordingVerifier(VerificationGate):
        def __init__(self):
            self.calls = 0

        def verify(self, predicted, actual, mode="exact", **kwargs):
            self.calls += 1
            return VerificationGate.verify(predicted, actual, mode=mode, **kwargs)

    async def run():
        verifier = RecordingVerifier()
        controller = TurnSpeculationController(verifier=verifier)

        async def world(call, history):
            return "value"

        async def tool(call):
            return "value"

        engine = SpeculativeAgentEngine(
            model_for(""), world, turn_controller=controller
        )
        _, _, verified = await engine.execute_step_speculative([], tool)
        assert verified is True
        assert engine.turn_controller is controller
        assert verifier.calls >= 1

    asyncio.run(run())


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
        target = OpenAICompatibleTarget(client, "target", max_completion_tokens=17)
        completions.messages.append(SimpleNamespace(
            tool_calls=[SimpleNamespace(function=SimpleNamespace(
                arguments='{"name":"git_head","arguments":{}}'
            ))],
            content=None,
        ))
        result = await target([{"role": "user", "content": "inspect"}])
        assert result == {"tool": "git_head", "args": {}}
        assert completions.requests[-1]["tool_choice"] == "required"
        assert completions.requests[-1]["max_tokens"] == 17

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


def test_openai_target_accepts_native_tool_schemas_and_world_model_omits_history():
    from types import SimpleNamespace
    from spec_agent.core.engine import ToolCall
    from spec_agent.models.local_vllm import OpenAICompatibleTarget, OpenAICompatibleWorldModel

    class FakeCompletions:
        def __init__(self):
            self.requests = []

        async def create(self, **request):
            self.requests.append(request)
            message = (
                SimpleNamespace(tool_calls=None, content="prediction")
                if request.get("model") == "small"
                else SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(
                    name="lookup", arguments='{"key":"x"}'
                ))], content=None)
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    async def run():
        completions = FakeCompletions()
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        schemas = [{"type": "function", "function": {
            "name": "lookup", "parameters": {"type": "object"},
        }}]
        target = OpenAICompatibleTarget(client, "target", tools=schemas)
        result = await target([{"role": "user", "content": "lookup"}])
        assert result == {"tool": "lookup", "args": {"key": "x"}}
        assert completions.requests[-1]["tools"] == schemas
        assert completions.requests[-1]["tool_choice"] == "auto"
        messages = target._messages([
            {"role": "assistant", "tool_call": {"name": "lookup", "arguments": {"key": "x"}}},
            {"role": "tool", "name": "lookup", "content": "value"},
        ], native_tools=True)
        assert messages[0]["tool_calls"][0]["function"]["name"] == "lookup"
        assert messages[0]["tool_calls"][0]["function"]["arguments"] == '{"key": "x"}'

        world = OpenAICompatibleWorldModel(client, "small")
        await world(ToolCall("lookup", {"key": "x"}), [{"role": "tool", "content": "SECRET"}])
        request_text = completions.requests[-1]["messages"][-1]["content"]
        assert "SECRET" not in request_text
        assert "history" not in request_text
        scoped_world = OpenAICompatibleWorldModel(
            client, "small", context_fingerprint=lambda _call: "workspace-digest"
        )
        await scoped_world(ToolCall("lookup", {"key": "x"}), [])
        assert "workspace-digest" in completions.requests[-1]["messages"][-1]["content"]

    asyncio.run(run())


def test_engine_times_out_unresponsive_target_call_with_controlled_error():
    async def run():
        async def never_target(_history):
            await asyncio.Event().wait()

        engine = SpeculativeAgentEngine(
            never_target, lambda *_: asyncio.sleep(0, result="unused"), llm_timeout_s=0.01
        )
        with pytest.raises(TimeoutError, match="target LLM call timed out"):
            await engine.execute_step_sequential([], lambda _call: asyncio.sleep(0, result="unused"))

    asyncio.run(run())


def test_predictor_timeout_falls_back_to_real_tool_and_corrective_target():
    async def run():
        tool_calls = []
        predictor_cancelled = asyncio.Event()

        async def target(history):
            if not history:
                return {"tool": "inspect", "args": {}}
            return {"content": "corrected from actual"}

        async def never_predictor(_call, _history):
            try:
                await asyncio.Event().wait()
            finally:
                predictor_cancelled.set()

        async def tool(call):
            tool_calls.append(call.name)
            return "actual"

        engine = SpeculativeAgentEngine(
            target, never_predictor, predictor_timeout_s=0.01
        )
        history, _elapsed, verified = await engine.execute_step_speculative([], tool)
        assert verified is False
        assert tool_calls == ["inspect"]
        assert history[-1]["content"] == "corrected from actual"
        assert predictor_cancelled.is_set()

    asyncio.run(run())


def test_cost_aware_gate_bypasses_fast_and_enables_heavy_tool():
    from spec_agent.core.gate import AdaptiveSpeculationGate

    gate = AdaptiveSpeculationGate(
        expected_tool_latencies_ms={"pytest_suite": 800.0},
        prediction_latency_ms=20.0,
        continuation_latency_ms=400.0,
        rollback_latency_ms=400.0,
    )
    assert not gate.evaluate("git_status").should_speculate
    gate.record_tool_latency("git_status", 2000.0)
    assert gate.evaluate("git_status").should_speculate
    heavy = gate.evaluate("pytest_suite")
    assert heavy.should_speculate
    assert heavy.expected_saving_ms > 0

    gate.record_telemetry("pytest_suite", tool_latency_ms=810, verified=False)
    # After a miss, observed confidence is below the configured floor.
    assert not gate.evaluate("pytest_suite").should_speculate


def test_adaptive_engine_runs_fast_tool_sequentially_and_records_latency():
    from spec_agent.core.gate import AdaptiveSpeculationGate

    async def run():
        calls = []
        async def target(history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "git_status", "args": {}}
        async def world(call, history):
            raise AssertionError("cold fast path must not call the predictor")
        async def tool(call):
            calls.append(call.name)
            return "working tree clean"
        gate = AdaptiveSpeculationGate()
        engine = SpeculativeAgentEngine(target, world, adaptive_gate=gate)
        history, elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert not decision.should_speculate
        assert verified is None
        assert elapsed > 0
        assert calls == ["git_status"]
        assert gate.profile("git_status").latencies_ms
        assert history[-1]["content"] == "done"
    asyncio.run(run())


def test_adaptive_engine_speculates_for_heavy_tool_and_updates_hit_rate():
    from spec_agent.core.gate import AdaptiveSpeculationGate

    async def run():
        async def target(history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "pytest_suite", "args": {}}
        async def world(call, history):
            return "passed"
        async def tool(call):
            return "passed"
        gate = AdaptiveSpeculationGate(expected_tool_latencies_ms={"pytest_suite": 800})
        engine = SpeculativeAgentEngine(target, world, adaptive_gate=gate)
        _history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert decision.should_speculate
        assert verified is True
        assert gate.profile("pytest_suite").hit_rate == 1.0
    asyncio.run(run())


def test_provider_cache_usage_counter_is_optional_telemetry():
    from types import SimpleNamespace
    from spec_agent.models.local_vllm import _usage_snapshot

    response = SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=8,
        total_tokens=108,
        prompt_tokens_details=SimpleNamespace(cached_tokens=64),
    ))
    assert _usage_snapshot(response, "local-target") == {
        "model": "local-target",
        "prompt_tokens": 100,
        "completion_tokens": 8,
        "total_tokens": 108,
        "cached_prompt_tokens": 64,
    }
    assert _usage_snapshot(SimpleNamespace(), "no-usage-provider") is None


def test_adaptive_gate_uses_expected_cost_break_even_equation():
    from pytest import approx
    from spec_agent.core.gate import AdaptiveSpeculationGate

    fast = AdaptiveSpeculationGate(
        expected_tool_latencies_ms={"quick": 4.0},
        prediction_latency_ms=15.0,
        continuation_latency_ms=450.0,
        rollback_latency_ms=450.0,
        scheduling_overhead_ms=1.0,
        verification_overhead_ms=1.0,
        known_fast_tools=set(),
    ).evaluate("quick")
    assert fast.expected_saving_ms == approx(-13.0)
    assert not fast.should_speculate

    heavy = AdaptiveSpeculationGate(
        expected_tool_latencies_ms={"tests": 800.0},
        prediction_latency_ms=20.0,
        continuation_latency_ms=400.0,
        rollback_latency_ms=400.0,
        scheduling_overhead_ms=1.0,
        verification_overhead_ms=1.0,
        known_fast_tools=set(),
    ).evaluate("tests")
    assert heavy.expected_saving_ms == approx(198.0)
    assert heavy.should_speculate


def test_abstract_state_verification_canonicalizes_target_context():
    import runpy
    from pathlib import Path
    from spec_agent.core.engine import SpeculativeAgentEngine

    benchmark_path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_agent_benchmark.py"
    abstract_state = runpy.run_path(str(benchmark_path))["benchmark_abstract_state"]
    predicted = "exit_code: 0\nstdout:\n23 passed in 0.02s\nstderr:\n"
    actual = "exit_code: 0\nstdout:\n23 passed in 0.04s\nstderr:\n"
    different = "exit_code: 0\nstdout:\n22 passed in 0.04s\nstderr:\n"
    assert VerificationGate.verify(predicted, actual, "abstract", abstract_state_extractor=abstract_state)
    assert not VerificationGate.verify(predicted, different, "abstract", abstract_state_extractor=abstract_state)
    failed = "exit_code: 1\nstdout:\n23 passed, 1 failed in 0.04s\nstderr:\n"
    assert not VerificationGate.verify(predicted, failed, "abstract", abstract_state_extractor=abstract_state)

    async def run():
        target_observations = []
        async def target(history):
            if history and history[-1].get("role") == "tool":
                observed = history[-1]["content"]
                target_observations.append(observed)
                return {"content": f"continue:{observed}"}
            return {"tool": "pytest_suite", "args": {}}
        async def world(call, history):
            return predicted
        async def tool(call):
            return actual

        engine = SpeculativeAgentEngine(
            target, world, verification_mode="abstract", abstract_state_extractor=abstract_state
        )
        initial = [{"role": "user", "content": "run tests"}]
        speculative_history, _, accepted = await engine.execute_step_speculative(initial, tool)
        sequential_history, _ = await engine.execute_step_sequential(initial, tool)
        assert accepted
        assert target_observations[0] == target_observations[1]
        assert speculative_history == sequential_history
    asyncio.run(run())


def test_pytest_canonicalization_only_removes_passing_summary_duration():
    from spec_agent.tools import canonicalize_pytest_output

    one = "exit_code: 0\nstdout:\nwarning: retained\n23 passed in 0.24s\nstderr:\n"
    two = "exit_code: 0\nstdout:\nwarning: retained\n23 passed in 0.25s\nstderr:\n"
    expected = "exit_code: 0\nstdout:\nwarning: retained\n23 passed\nstderr:\n"
    assert canonicalize_pytest_output(one) == expected
    assert canonicalize_pytest_output(two) == expected
    assert canonicalize_pytest_output(canonicalize_pytest_output(one)) == expected

    failed = "exit_code: 1\nstdout:\nFAILED test_x.py::test_y\ntraceback line\n1 failed in 0.24s\nstderr:\n"
    assert canonicalize_pytest_output(failed) == failed

    no_summary = "exit_code: 0\nstdout:\ncustom command output in 0.24s\nstderr:\n"
    assert canonicalize_pytest_output(no_summary) == no_summary


def test_asv_mismatch_preserves_full_pytest_failure_output_for_recovery():
    import json
    import runpy
    from pathlib import Path

    from spec_agent.core.engine import SpeculativeAgentEngine

    benchmark_path = Path(__file__).resolve().parents[1] / "benchmarks" / "run_agent_benchmark.py"
    abstract_state = runpy.run_path(str(benchmark_path))["benchmark_abstract_state"]
    predicted = "exit_code: 0\nstdout:\n24 passed in 0.02s\nstderr:\n"
    failure = (
        "exit_code: 1\nstdout:\nFAILED tests/test_auth.py::test_token\n"
        "Traceback (most recent call last):\n  AssertionError: token rejected\n"
        "1 failed in 0.03s\nstderr:\n"
    )

    async def run():
        seen = []
        async def target(history):
            if history and history[-1].get("role") == "tool":
                seen.append(history[-1]["content"])
                return {"content": "diagnostic received"}
            return {"tool": "pytest_suite", "args": {}}
        async def world(call, history):
            return predicted
        async def tool(call):
            return failure

        engine = SpeculativeAgentEngine(
            target, world, verification_mode="abstract", abstract_state_extractor=abstract_state
        )
        result, _, verified = await engine.execute_step_speculative([], tool)
        assert not verified
        state = json.loads(seen[-1])
        assert state["exit_code"] == 1
        assert state["semantic_payload"]["raw_output"] == failure
        assert result[-2]["content"] == seen[-1]
    asyncio.run(run())
