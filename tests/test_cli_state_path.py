from __future__ import annotations

import pytest

from spec_agent import cli


@pytest.mark.asyncio
async def test_wrap_state_path_alias_and_mcp_environment_default(monkeypatch):
    wrap = cli._parser().parse_args([
        "wrap", "--upstream", "https://example.invalid/v1", "--workspace", ".",
        "--state-path", "/tmp/spec-agent-state.json", "--max-prefetch-branches", "2",
        "--max-concurrent-prefetches", "3", "--", "echo", "ok",
    ])
    assert wrap.bayesian_state_file == "/tmp/spec-agent-state.json"
    assert wrap.max_prefetch_branches == 2
    assert wrap.max_concurrent_prefetches == 3

    captured = {}

    async def fake_mcp_wrap(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return 0

    monkeypatch.setenv("SPEC_AGENT_STATE_PATH", "/tmp/shared-from-wrap.json")
    monkeypatch.setattr(cli, "run_mcp_wrap", fake_mcp_wrap)
    args = cli._parser().parse_args(["mcp-wrap", "--workspace", ".", "--", "echo", "server"])
    assert await cli._mcp_wrap(args) == 0
    assert captured["state_file"] == "/tmp/shared-from-wrap.json"
    assert captured["command"] == ["echo", "server"]
