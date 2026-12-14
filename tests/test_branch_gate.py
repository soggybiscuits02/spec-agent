from __future__ import annotations

import asyncio

import pytest

from spec_agent.core.bayesian import BayesianOutcomeModel
from spec_agent.core.engine import SpeculativeAgentEngine, ToolCall
from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.core.prediction import OutcomePrediction


def configured_gate() -> AdaptiveSpeculationGate:
    return AdaptiveSpeculationGate(
        expected_tool_latencies_ms={"pytest_suite": 800.0},
        prediction_latency_ms=20.0,
        continuation_latency_ms=400.0,
        rollback_latency_ms=400.0,
        scheduling_overhead_ms=1.0,
        verification_overhead_ms=1.0,
        cancellation_latency_ms=1.0,
        known_fast_tools=set(),
    )


def test_gate_telemetry_is_bounded_and_recent_hit_rate_recovers():
    gate = configured_gate()
    for _ in range(10_000):
        gate.record_telemetry("pytest_suite", tool_latency_ms=10, verified=False)
    profile = gate.profile("pytest_suite")
    assert len(profile.latencies_ms) == 20
    assert len(profile.recent_outcomes) == 20
    assert profile.hit_rate == 0.0
    for _ in range(20):
        gate.record_telemetry("pytest_suite", tool_latency_ms=10, verified=True)
    assert profile.hit_rate == 1.0
    assert profile.total == 10_020
    assert profile.hits == 20


def test_width_selector_enumerates_latency_compute_objective():
    outcomes = [OutcomePrediction("pass", 0.55), OutcomePrediction("fail", 0.40)]
    width_two = configured_gate().choose_branch_width(
        "pytest_suite",
        outcomes,
        max_branches=2,
        compute_units_per_branch=[100.0, 100.0],
        compute_weight_ms_per_unit=0.5,
        contention_alpha=0.1,
    )
    assert width_two.branch_width == 2
    assert width_two.estimated_hit_rate == pytest.approx(0.95)
    assert width_two.estimated_total_latency_ms == pytest.approx(822.0)
    assert width_two.estimated_objective_ms == pytest.approx(922.0)
    assert width_two.estimated_compute_units == 200.0
    assert width_two.expected_saving_ms > 0

    too_expensive = configured_gate().choose_branch_width(
        "pytest_suite",
        outcomes,
        max_branches=2,
        compute_units_per_branch=[100.0, 100.0],
        compute_weight_ms_per_unit=3.0,
        contention_alpha=0.1,
    )
    assert too_expensive.branch_width == 0
    assert not too_expensive.should_speculate


def test_width_selector_stays_single_branch_without_compute_estimates():
    decision = configured_gate().choose_branch_width(
        "pytest_suite",
        [OutcomePrediction("pass", 0.55), OutcomePrediction("fail", 0.40)],
        max_branches=2,
    )
    assert decision.branch_width == 1


def test_cantelli_bound_is_bounded_at_probability_edges_and_rejects_bad_delta():
    gate = configured_gate()
    for probability in (0.0, 1.0):
        outcome = OutcomePrediction(
            f"edge-{probability}", probability,
            posterior_variance=0.0, posterior_concentration=2.0,
        )
        decision = gate.choose_branch_width(
            "pytest_suite", [outcome], max_branches=1, probability_failure_delta=0.05
        )
        assert 0.0 <= decision.estimated_hit_rate <= 1.0
        assert decision.estimated_hit_rate == probability
    with pytest.raises(ValueError, match="strictly between"):
        gate.choose_branch_width(
            "pytest_suite", [], max_branches=1, probability_failure_delta=0.0
        )


def test_width_selector_requires_cost_units_for_positive_compute_weight():
    with pytest.raises(ValueError, match="requires per-branch"):
        configured_gate().choose_branch_width(
            "pytest_suite",
            [OutcomePrediction("pass", 0.9)],
            max_branches=1,
            compute_weight_ms_per_unit=1.0,
        )


def test_width_selector_abstains_for_invalid_probability_mass():
    with pytest.raises(ValueError, match="sum to at most one"):
        configured_gate().choose_branch_width(
            "pytest_suite",
            [OutcomePrediction("a", 0.8), OutcomePrediction("b", 0.8)],
            max_branches=2,
        )


def test_adaptive_engine_uses_bayesian_posterior_to_select_two_branches():
    async def run() -> None:
        predictor = BayesianOutcomeModel(lambda _call: "same-context")
        call = ToolCall("pytest_suite", {})
        for _ in range(10):
            predictor.observe(call, "pass")
        for _ in range(7):
            predictor.observe(call, "fail")

        started = {"pass": asyncio.Event(), "fail": asyncio.Event()}

        async def target(history):
            if not history or history[-1].get("role") != "tool":
                return {"tool": call.name, "args": call.arguments}
            result = history[-1]["content"]
            started[result].set()
            return {"content": f"continue:{result}"}

        async def tool(_call):
            await asyncio.gather(*(event.wait() for event in started.values()))
            return "fail"

        gate = configured_gate()
        engine = SpeculativeAgentEngine(
            target,
            predictor,
            adaptive_gate=gate,
            max_speculative_branches=2,
            adaptive_compute_units_per_branch=[100.0, 100.0],
            adaptive_compute_weight_ms_per_unit=0.5,
        )
        history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert decision.branch_width == 2
        assert decision.posterior_hit_mean == pytest.approx(0.95)
        posterior_std = (0.95 * 0.05 / 21) ** 0.5
        assert decision.posterior_hit_std == pytest.approx(posterior_std)
        cantelli_lcb = max(0.0, 0.95 - posterior_std * ((1 - 0.05) / 0.05) ** 0.5)
        assert decision.estimated_hit_rate == pytest.approx(cantelli_lcb)
        assert 0 <= decision.estimated_hit_rate <= 1
        assert verified is True
        assert engine.last_step_metrics["branch_count"] == 2
        assert history[-1]["content"] == "continue:fail"

    asyncio.run(run())
