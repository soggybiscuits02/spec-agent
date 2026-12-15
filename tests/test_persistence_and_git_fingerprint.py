from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import time

import pytest

from spec_agent.core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint
from spec_agent.core.engine import ToolCall


def git(root, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_bayesian_state_persists_atomically_with_private_mode_and_reloads(tmp_path):
    call = ToolCall("lookup", {"key": "value"})
    state_file = tmp_path / ".spec_agent_cache" / "bayesian.json"
    fingerprint = lambda _call: "workspace-v1"
    first = BayesianOutcomeModel(fingerprint, persistence_path=state_file)
    first.observe(call, "actual-output")

    assert state_file.exists()
    if os.name == "posix":
        assert stat.S_IMODE(state_file.stat().st_mode) == 0o600
    assert not list(state_file.parent.glob("*.tmp"))

    second = BayesianOutcomeModel(fingerprint, persistence_path=state_file)
    outcomes = second.posterior_outcomes(call)
    assert outcomes and outcomes[0].output == "actual-output"


def test_persisted_bayesian_state_is_invalidated_on_context_change(tmp_path):
    call = ToolCall("inspect", {})
    state_file = tmp_path / ".spec_agent_cache" / "bayesian.json"
    current_context = ["before"]
    model = BayesianOutcomeModel(lambda _call: current_context[0], persistence_path=state_file)
    model.observe(call, "old-state")

    current_context[0] = "after"
    assert model.posterior_outcomes(call) == []
    reloaded = BayesianOutcomeModel(lambda _call: "after", persistence_path=state_file)
    assert reloaded.posterior_outcomes(call) == []


def test_git_workspace_fingerprint_tracks_head_diff_and_untracked_contents(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    tracked = root / "tracked.txt"
    tracked.write_text("base")
    git(root, "add", "tracked.txt")
    git(root, "commit", "-qm", "init")

    fingerprint = GitWorkspaceFingerprint(root, ttl_seconds=0)
    initial = fingerprint()
    assert isinstance(initial, str)

    tracked.write_text("modified")
    tracked_digest = fingerprint()
    assert tracked_digest and tracked_digest != initial

    untracked = root / "new.txt"
    untracked.write_text("alpha")
    first_untracked_digest = fingerprint()
    assert first_untracked_digest and first_untracked_digest != tracked_digest
    metadata = untracked.stat()
    untracked.write_text("bravo")  # same length; path/size/mtime-only hashing would miss this
    os.utime(untracked, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    second_untracked_digest = fingerprint()
    assert second_untracked_digest and second_untracked_digest != first_untracked_digest


def test_git_fingerprint_skips_submodule_probe_without_gitmodules(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    tracked = root / "tracked.txt"
    tracked.write_text("base")
    git(root, "add", "tracked.txt")
    git(root, "commit", "-qm", "init")

    fingerprint = GitWorkspaceFingerprint(root, ttl_seconds=0)
    calls: list[tuple[str, ...]] = []
    original_git = fingerprint._git

    def tracking_git(*args: str):
        calls.append(args)
        return original_git(*args)

    monkeypatch.setattr(fingerprint, "_git", tracking_git)
    digest = fingerprint()
    assert isinstance(digest, str)
    assert ("submodule", "status", "--recursive") not in calls


def test_git_fingerprint_reuses_recent_digest_within_short_ttl(tmp_path, monkeypatch):
    fingerprint = GitWorkspaceFingerprint(tmp_path, ttl_seconds=1.0)
    calls = []

    def compute(_call=None):
        calls.append(1)
        return "digest"

    monkeypatch.setattr(fingerprint, "_compute", compute)
    assert fingerprint() == "digest"
    assert fingerprint() == "digest"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_async_git_fingerprint_keeps_event_loop_responsive(tmp_path, monkeypatch):
    fingerprint = GitWorkspaceFingerprint(tmp_path, ttl_seconds=0)

    def slow_compute(_call=None):
        time.sleep(0.08)
        return "async-digest"

    monkeypatch.setattr(fingerprint, "_compute", slow_compute)
    started = time.perf_counter()

    async def heartbeat():
        await asyncio.sleep(0.005)
        return time.perf_counter() - started

    value, heartbeat_elapsed = await asyncio.gather(
        fingerprint.aget_digest(), heartbeat()
    )
    assert value == "async-digest"
    assert heartbeat_elapsed < 0.05


def test_git_workspace_fingerprint_fails_closed_for_oversized_snapshot(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    file = root / "large.txt"
    file.write_text("some content")
    git(root, "add", "large.txt")
    git(root, "commit", "-qm", "init")
    assert GitWorkspaceFingerprint(root, max_snapshot_bytes=1)() is None
