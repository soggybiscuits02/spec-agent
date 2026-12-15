from __future__ import annotations

import multiprocessing
import os
import stat

from spec_agent.core.bayesian import BayesianOutcomeModel
from spec_agent.core.engine import ToolCall


def _write_observations(state_path: str, count: int, output: str) -> None:
    model = BayesianOutcomeModel(
        lambda _call: "call-context",
        persistence_path=state_path,
        workspace_fingerprint="workspace-fingerprint",
    )
    call = ToolCall("shared-tool", {"key": "same"})
    for _ in range(count):
        model.observe(call, output)


def test_concurrent_processes_merge_only_their_deltas(tmp_path):
    state_path = tmp_path / "private" / "bayesian.json"
    workers = 4
    observations_each = 25
    processes = [
        multiprocessing.Process(
            target=_write_observations,
            args=(str(state_path), observations_each, "stable-output"),
        )
        for _ in range(workers)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    lock_path = state_path.with_suffix(state_path.suffix + ".lock")
    if os.name == "posix":
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600
    model = BayesianOutcomeModel(
        lambda _call: "call-context",
        persistence_path=state_path,
        workspace_fingerprint="workspace-fingerprint",
    )
    key = model._call_key(ToolCall("shared-tool", {"key": "same"}))
    counts = model._counts[(key, "call-context")]
    assert counts == {"stable-output": workers * observations_each}


def test_model_refreshes_disk_counts_after_another_process_writes(tmp_path):
    state_path = tmp_path / "private" / "bayesian.json"
    call = ToolCall("shared-tool", {})
    first = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace",
    )
    second = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace",
    )
    first.observe(call, "one")
    second.observe(call, "two")

    outcomes = first.posterior_outcomes(call, top_k=2)
    assert {item.output for item in outcomes} == {"one", "two"}
    reloaded = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace",
    )
    reloaded._key(call)
    call_key = reloaded._call_key(call)
    assert sum(reloaded._counts[(call_key, "ctx")].values()) == 2


def test_matching_state_scope_is_required_for_loading(tmp_path):
    state_path = tmp_path / "private" / "bayesian.json"
    call = ToolCall("tool", {})
    first = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace-A",
    )
    first.observe(call, "A-only")

    other_workspace = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace-B",
    )
    assert other_workspace.posterior_outcomes(call) == []


def test_unavailable_configured_workspace_fingerprint_does_not_persist(tmp_path):
    state_path = tmp_path / "private" / "bayesian.json"
    call = ToolCall("tool", {})
    model = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint=lambda: None,
    )
    model.observe(call, "unsafe-context")
    assert not state_path.exists()
    assert model.posterior_outcomes(call) == []


def test_repeated_sync_does_not_replay_flushed_local_deltas(tmp_path):
    state_path = tmp_path / "private" / "bayesian.json"
    call = ToolCall("tool", {})
    model = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace",
    )
    model.observe(call, "one")
    model._persist()
    model._persist()
    reloaded = BayesianOutcomeModel(
        lambda _call: "ctx", persistence_path=state_path,
        workspace_fingerprint="workspace",
    )
    key = reloaded._call_key(call)
    assert reloaded._counts[(key, "ctx")] == {"one": 1}
