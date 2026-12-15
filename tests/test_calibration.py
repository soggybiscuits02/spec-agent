from __future__ import annotations

import asyncio
import math
import os
import stat

import pytest

from spec_agent import CalibrationAuditor, OutcomePrediction, SpeculativeAgentEngine
from spec_agent.core.gate import AdaptiveSpeculationGate


def test_calibration_auditor_scores_multiclass_forecasts_and_unknown_mass():
    auditor = CalibrationAuditor(minimum_window_samples=10)
    auditor.observe(
        "inspect",
        [OutcomePrediction("A", 0.8), OutcomePrediction("B", 0.1)],
        "A",
    )
    metrics = auditor.metrics("inspect")
    assert metrics["samples"] == 1
    assert math.isclose(metrics["mean_brier_score"], 0.06)
    assert math.isclose(metrics["mean_surprise_nats"], -math.log(0.8))
    assert metrics["zero_probability_outcomes"] == 0

    auditor.observe("inspect", [OutcomePrediction("A", 1.0)], "unlisted")
    metrics = auditor.metrics("inspect")
    assert metrics["samples"] == 2
    assert metrics["zero_probability_outcomes"] == 1
    assert metrics["mean_surprise_nats"] > 10


def test_calibration_fallback_waits_for_window_then_abstains_on_undercoverage():
    auditor = CalibrationAuditor(window_size=5, minimum_window_samples=3)
    forecast = [OutcomePrediction("expected", 0.9)]
    for _ in range(2):
        auditor.observe(
            "unstable", forecast, "other", selected_lower_bound=0.8, selected_hit=False
        )
    assert not auditor.should_abstain("unstable")
    auditor.observe("unstable", forecast, "other", selected_lower_bound=0.8, selected_hit=False)
    assert auditor.should_abstain("unstable")
    metrics = auditor.metrics("unstable")
    assert metrics["empirical_selected_hit_rate"] == 0.0
    assert metrics["empirical_lower_bound_deficit"] == pytest.approx(0.8)


def test_calibration_metrics_persist_atomically_and_invalidate_on_workspace_digest(tmp_path):
    digest = ["workspace-a"]
    state_path = tmp_path / "calibration.json"
    auditor = CalibrationAuditor(
        window_size=4,
        minimum_window_samples=1,
        persistence_path=state_path,
        workspace_fingerprint=lambda: digest[0],
    )
    auditor.observe(
        "inspect", [OutcomePrediction("expected", 0.9)], "expected",
        selected_lower_bound=0.8, selected_hit=True,
    )
    if os.name == "posix":
        assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    state_text = state_path.read_text()
    assert "expected" not in state_text  # persisted metrics omit raw outcome text
    reloaded = CalibrationAuditor(
        window_size=4,
        minimum_window_samples=1,
        persistence_path=state_path,
        workspace_fingerprint=lambda: digest[0],
    )
    assert reloaded.metrics("inspect")["samples"] == 1
    digest[0] = "workspace-b"
    assert reloaded.metrics("inspect")["samples"] == 0


def test_calibration_windows_and_abstention_are_scoped_by_workspace_context():
    auditor = CalibrationAuditor(window_size=3, minimum_window_samples=2)
    forecast = [OutcomePrediction("expected", 0.9)]
    for _ in range(2):
        auditor.observe(
            "inspect", forecast, "other", selected_lower_bound=0.8,
            selected_hit=False, context_key="workspace-a",
        )
    assert auditor.should_abstain("inspect", context_key="workspace-a")
    assert not auditor.should_abstain("inspect", context_key="workspace-b")
    assert auditor.metrics("inspect", context_key="workspace-b")["samples"] == 0


def test_engine_records_forecast_and_adaptive_router_fails_closed_after_audit():
    class Target:
        async def __call__(self, history):
            if history and history[-1].get("role") == "tool":
                return {"content": "done"}
            return {"tool": "inspect", "args": {}}

    class PosteriorWorld:
        def __init__(self):
            self.prediction_calls = 0

        def posterior_outcomes(self, _call, _top_k):
            self.prediction_calls += 1
            return [OutcomePrediction(
                "actual",
                0.99,
                posterior_variance=0.99 * 0.01 / 10001,
                posterior_concentration=10000,
            )]

        async def __call__(self, _call, _history):
            return "actual"

    async def tool(_call):
        return "actual"

    async def run() -> None:
        auditor = CalibrationAuditor(window_size=4, minimum_window_samples=2)
        world = PosteriorWorld()
        gate = AdaptiveSpeculationGate(
            default_tool_latency_ms=1000,
            expected_tool_latencies_ms={"inspect": 1000},
            prediction_latency_ms=1,
            continuation_latency_ms=100,
            rollback_latency_ms=100,
            min_hit_rate=0,
        )
        engine = SpeculativeAgentEngine(
            Target(), world, adaptive_gate=gate,
            max_speculative_branches=2,
            calibration_auditor=auditor,
        )
        _history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert verified is True
        assert decision.should_speculate
        assert engine.last_step_metrics["calibration"]["samples"] == 1
        assert engine.last_step_metrics["calibration"]["cantelli_bound_samples"] == 1

        for _ in range(2):
            auditor.observe(
                "inspect", [OutcomePrediction("expected", 0.99)], "other",
                selected_lower_bound=0.9, selected_hit=False,
            )
        assert auditor.should_abstain("inspect")
        previous_calls = world.prediction_calls
        _history, _elapsed, verified, decision = await engine.execute_step_adaptive([], tool)
        assert verified is None
        assert not decision.should_speculate
        assert "calibration auditor" in decision.reason
        assert world.prediction_calls == previous_calls
        assert engine.last_step_metrics["calibration_abstained"] is True

    asyncio.run(run())
