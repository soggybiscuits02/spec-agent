from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.benchmark_bugfix_transition import run_demo


@pytest.mark.asyncio
async def test_real_pytest_http_sse_bugfix_transition_and_turn3_history_rewrite():
    report = await run_demo()
    baseline = report["baseline"]
    assert baseline["prefetch_attempts"] == 0
    assert baseline["speculative_hits"] == 0
    assert baseline["full_pass_output_forwarded"] is True
    assert report["candidate_prefetches"] == 2
    assert report["verified_summary_matches"] == 1
    assert report["speculative_hits"] == 1
    assert report["speculative_misses"] == 1
    assert report["warning_exit_code"] == 0
    assert report["warning_was_not_canonicalized_and_was_forwarded"] is True
    assert report["warning_fallback_response"] is True
    assert report["third_turn_history_rewrite"] is True
    assert report["live_model_or_provider_ttft_measured"] is False
