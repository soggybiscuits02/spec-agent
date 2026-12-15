from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from spec_agent.core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall


def _git_workspace(path: Path) -> None:
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)
    (path / "README.txt").write_text("mcp fixture\n")
    subprocess.run(["git", "-C", str(path), "add", "README.txt"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "fixture"], check=True)


def test_mcp_wrap_relays_jsonrpc_and_persists_workspace_bound_observation(tmp_path):
    workspace = tmp_path / "workspace"
    _git_workspace(workspace)
    state_file = tmp_path / "shared-state.json"
    request = {
        "jsonrpc": "2.0", "id": "request-1", "method": "tools/call",
        "params": {"name": "read_file", "arguments": {"path": "README.txt"}},
    }
    request_line = json.dumps(request, separators=(",", ":")).encode() + b"\n"
    child = r'''
import json, sys
for line in sys.stdin.buffer:
    message = json.loads(line)
    if message.get("method") == "tools/call":
        response = {"jsonrpc":"2.0", "id":message["id"], "result":{"content":[{"type":"text","text":"readme content"}]}}
        sys.stdout.buffer.write(json.dumps(response, separators=(",", ":")).encode() + bytes([10]))
        sys.stdout.buffer.flush()
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-m", "spec_agent.cli", "mcp-wrap", "--workspace", str(workspace),
         "--state-file", str(state_file), "--summary", "--", sys.executable, "-c", child],
        input=request_line, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=workspace, env=env, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    expected_response = {"jsonrpc": "2.0", "id": "request-1", "result": {
        "content": [{"type": "text", "text": "readme content"}],
    }}
    assert completed.stdout == json.dumps(expected_response, separators=(",", ":")).encode() + b"\n"
    assert b'"tools_observed": 1' in completed.stderr
    assert state_file.exists()

    fingerprint = GitWorkspaceFingerprint(workspace)(None)
    assert fingerprint is not None
    model = BayesianOutcomeModel(
        lambda call: call.context_key,
        persistence_path=state_file,
        workspace_fingerprint=fingerprint,
    )
    call = ContextualToolCall("read_file", {"path": "README.txt"}, f"workspace:{fingerprint}")
    assert model.posterior_outcomes(call, 1)[0].output == "readme content"

    proxy = OpenAIChatCompletionsProxy(
        "http://127.0.0.1:12345/v1", workspace_root=str(workspace),
        bayesian_state_file=str(state_file),
    )
    proxy_context = asyncio.run(proxy.coordinator._context_key([]))
    proxy_call = ContextualToolCall("read_file", {"path": "README.txt"}, proxy_context)
    assert proxy.coordinator.model.posterior_outcomes(proxy_call, 1)[0].output == "readme content"


def test_mcp_wrap_does_not_learn_notifications_or_non_tool_methods(tmp_path):
    workspace = tmp_path / "workspace"
    _git_workspace(workspace)
    state_file = tmp_path / "state.json"
    child = r'''
import json, sys
for line in sys.stdin.buffer:
    message = json.loads(line)
    if "id" in message:
        response = {"jsonrpc":"2.0", "id":message["id"], "result":{}}
        sys.stdout.buffer.write(json.dumps(response, separators=(",", ":")).encode() + bytes([10]))
        sys.stdout.buffer.flush()
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    messages = [
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    payload = b"".join(json.dumps(message, separators=(",", ":")).encode() + b"\n" for message in messages)
    completed = subprocess.run(
        [sys.executable, "-m", "spec_agent.cli", "mcp-wrap", "--workspace", str(workspace),
         "--state-file", str(state_file), "--summary", "--", sys.executable, "-c", child],
        input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=workspace, env=env, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    assert json.loads(completed.stdout) == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert b'"tools_observed": 0' in completed.stderr
    assert not state_file.exists()
