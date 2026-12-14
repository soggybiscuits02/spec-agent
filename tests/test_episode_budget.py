from __future__ import annotations

import asyncio

from spec_agent.core.budget import EpisodeBudgetController
from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.core.gate import AdaptiveSpeculationGate


def test_episode_budget_reserves_enforceable_work_and_latches():
    budget = EpisodeBudgetController(
        max_wasted_continuation_tokens=12,
        max_aborted_branches=3,
        max_consecutive_misses=2,
        max_speculative_wall_clock_overshoot_ms=100,
    )
    assert budget.admissible_branch_count(4, max_tokens_per_branch=5) == 2
    assert budget.reserve(2, max_tokens_per_branch=5)
    assert budget.locked_out is False
    assert budget.admissible_branch_count(1, max_tokens_per_branch=5) == 0
    assert budget.locked_out is True
    assert budget.metrics()["reserved_wasted_tokens"] == 10
    budget.record_wasted_branches(1)
    assert budget.metrics()["wasted_branches"] == 1
    budget.reset()
    assert budget.metrics()["state"] == "active"
    assert budget.metrics()["wasted_branches"] == 0


def test_in_flight_reservations_temporarily_consume_capacity_without_lockout():
    budget = EpisodeBudgetController(max_aborted_branches=2)
    assert budget.reserve(2, max_tokens_per_branch=None)
    assert budget.admissible_branch_count(1, max_tokens_per_branch=None) == 0
    assert not budget.locked_out
    budget.settle_branches(reserved=2, wasted=0)
    assert budget.admissible_branch_count(1, max_tokens_per_branch=None) == 1


def test_verified_hits_do_not_consume_aborted_branch_budget():
    budget = EpisodeBudgetController(max_aborted_branches=3)
    for _ in range(20):
        assert budget.reserve(1, max_tokens_per_branch=None)
        budget.settle_branches(reserved=1, wasted=0)
        budget.record_outcome(verified=True)
    metrics = budget.metrics()
    assert metrics["hits"] == 20
    assert metrics["wasted_branches"] == 0
    assert metrics["in_flight_branches"] == 0
    assert not budget.locked_out


def test_missing_target_token_cap_fails_closed_when_token_budget_configured():
    budget = EpisodeBudgetController(max_wasted_continuation_tokens=10)
    assert budget.admissible_branch_count(1, max_tokens_per_branch=None) == 0
    assert budget.locked_out
    assert "token cap" in budget.lockout_reason


def test_consecutive_misses_and_cumulative_overshoot_latch():
    budget = EpisodeBudgetController(
        max_consecutive_misses=2,
        max_speculative_wall_clock_overshoot_ms=10,
    )
    budget.record_outcome(verified=False, wall_clock_overshoot_ms=4)
    budget.record_outcome(verified=True, wall_clock_overshoot_ms=8)
    assert budget.metrics()["consecutive_misses"] == 0
    assert budget.metrics()["wall_clock_overshoot_ms"] == 4
    budget.record_outcome(verified=False, wall_clock_overshoot_ms=6)
    assert budget.locked_out
    assert budget.metrics()["wall_clock_overshoot_ms"] == 10


def test_adaptive_routing_falls_back_after_episode_budget_lockout():
    async def run():
        async def target(history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "slow", "args": {}}

        async def world(_call, _history):
            return "different"

        async def tool(_call):
            return "actual"

        gate = AdaptiveSpeculationGate(
            expected_tool_latencies_ms={"slow": 1000},
            prediction_latency_ms=1,
            continuation_latency_ms=1,
            known_fast_tools=frozenset(),
            min_hit_rate=0,
        )
        budget = EpisodeBudgetController(max_consecutive_misses=1)
        budget.record_outcome(verified=False, wall_clock_overshoot_ms=1)
        engine = SpeculativeAgentEngine(
            target, world, adaptive_gate=gate, episode_budget_controller=budget,
        )
        _history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert verified is None
        assert not decision.should_speculate
        assert "latched" in decision.reason
        assert engine.last_step_metrics["branch_count"] == 0

    asyncio.run(run())


def test_adaptive_engine_reserves_target_enforced_branch_tokens():
    async def run():
        async def target(history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "slow", "args": {}}

        target.max_completion_tokens = 5

        async def world(_call, _history):
            return "actual"

        async def tool(_call):
            return "actual"

        gate = AdaptiveSpeculationGate(
            default_tool_latency_ms=500,
            prediction_latency_ms=1,
            continuation_latency_ms=450,
            rollback_latency_ms=0,
            scheduling_overhead_ms=0,
            verification_overhead_ms=0,
            cancellation_latency_ms=0,
            known_fast_tools=frozenset(),
            min_hit_rate=0,
        )
        budget = EpisodeBudgetController(max_wasted_continuation_tokens=5)
        engine = SpeculativeAgentEngine(
            target, world, adaptive_gate=gate, episode_budget_controller=budget,
        )
        _history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert decision.should_speculate
        assert verified is True
        metrics = budget.metrics()
        assert metrics["reserved_wasted_tokens"] == 5
        assert metrics["state"] == "sequential_lockout"

    asyncio.run(run())


def test_explicit_speculative_mode_also_obeys_latched_budget():
    async def run():
        calls = []

        async def target(history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "slow", "args": {}}

        async def world(_call, _history):
            calls.append("predict")
            return "actual"

        async def tool(_call):
            calls.append("tool")
            return "actual"

        budget = EpisodeBudgetController(max_consecutive_misses=0)
        engine = SpeculativeAgentEngine(target, world, episode_budget_controller=budget)
        _history, _elapsed, verified = await engine.execute_step_speculative([], tool)
        assert verified is None
        assert calls == ["tool"]
        assert engine.last_step_metrics["branch_count"] == 0
        assert budget.locked_out

    asyncio.run(run())
