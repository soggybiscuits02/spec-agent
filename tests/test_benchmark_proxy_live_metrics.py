from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.benchmark_proxy_live import Metrics, _proof_metrics


def test_live_benchmark_reports_defined_latency_metrics_without_inventing_token_usage():
    report = _proof_metrics({
        "passthrough": {"next_turn_client_ttft": {"mean_ms": 200.0, "median_ms": 210.0}},
        "speculative": {
            "next_turn_client_ttft": {"mean_ms": 100.0, "median_ms": 100.0},
            "verified_hit_next_turn_ttft": {"mean_ms": 40.0},
            "miss_next_turn_ttft": {"mean_ms": 250.0},
        },
    })
    assert report["hit_ttft_ms"] == 40.0
    assert report["step_speedup_p50"] == pytest.approx(2.1)
    assert report["step_speedup_mean"] == pytest.approx(2.0)
    assert report["hit_only_step_speedup"] == pytest.approx(5.0)
    assert report["miss_tax_pct"] == pytest.approx(25.0)
    assert report["token_overhead_ratio"] is None
    assert "losing branches" in report["token_overhead_unavailable_reason"]


def test_live_benchmark_marks_metrics_unavailable_without_both_traces():
    report = _proof_metrics({"passthrough": {"error": "offline"}})
    assert report["hit_ttft_ms"] is None
    assert report["step_speedup_p50"] is None
    assert report["step_speedup_mean"] is None
    assert report["hit_only_step_speedup"] is None
    assert report["miss_tax_pct"] is None
    assert report["token_overhead_ratio"] is None


def test_live_benchmark_summary_includes_per_step_samples():
    summary = Metrics(
        round_trip_ms=[11.0, 12.0],
        next_turn_ttft_ms=[500.0, 20.0, 560.0],
        hit_next_turn_ttft_ms=[20.0],
        miss_next_turn_ttft_ms=[],
    ).summary()
    assert summary["next_turn_client_ttft"]["samples_ms"] == [500.0, 20.0, 560.0]
    assert summary["next_turn_client_ttft"]["median_ms"] == 500.0
