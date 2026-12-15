from __future__ import annotations

import asyncio
import json

import pytest

from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.proxy import OpenAIChatCompletionsProxy


TOOL_ID = "call_test_suite"
ARGS = '{"command":"pytest -q"}'
TOOL_CALL_SSE = (
    "data: " + json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": TOOL_ID, "type": "function", "function": {
            "name": "pytest", "arguments": ARGS,
        }}
    ]}, "finish_reason": None}]}) + "\n\n"
    + 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    + "data: [DONE]\n\n"
).encode()


def _base_body(messages=None):
    return {
        "model": "mock-target",
        "stream": True,
        "max_tokens": 32,
        "messages": messages or [{"role": "user", "content": "run the tests"}],
        "tools": [{
            "type": "function",
            "function": {"name": "pytest", "parameters": {"type": "object"}},
        }],
    }


def _tool_result(output: str):
    return _base_body([
        {"role": "user", "content": "run the tests"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": TOOL_ID,
            "type": "function",
            "function": {"name": "pytest", "arguments": ARGS},
        }]},
        {"role": "tool", "tool_call_id": TOOL_ID, "content": output},
    ])


async def _request(port: int, payload: dict, digest: str):
    body = json.dumps(payload, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        b"Authorization: Bearer test-key\r\nContent-Type: application/json\r\n"
        + f"X-Spec-Agent-Workspace-Digest: {digest}\r\n".encode()
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    headers = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        headers.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    return bytes(headers), response


async def _send_upstream(writer: asyncio.StreamWriter, body: bytes):
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_output", "expected_hit", "expected_forwarded"),
    [
        (".....                                                                    [100%]\n5 passed in 0.03s\n", True, "5 passed"),
        (
            "..... [100%]\n5 passed in 0.03s\n\n"
            "=============================== warnings summary ===============================\n"
            "warning: plugin diagnostic\n",
            False,
            "warning: plugin diagnostic",
        ),
    ],
)
async def test_proxy_counterfactual_transition_clean_hit_or_warning_miss(
    second_output, expected_hit, expected_forwarded
):
    upstream_tool_bodies = []
    candidate_started = asyncio.Event()

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            await reader.readline()
            headers = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                name, value = line.decode().split(":", 1)
                headers[name.lower()] = value.strip()
            payload = json.loads(await reader.readexactly(int(headers["content-length"])))
            tool_msgs = [m for m in payload.get("messages", []) if m.get("role") == "tool"]
            if tool_msgs:
                content = tool_msgs[-1]["content"]
                upstream_tool_bodies.append(content)
                if content == "5 passed":
                    candidate_started.set()
                body = b'data: {"choices":[{"delta":{"content":"next"}}]}\n\ndata: [DONE]\n\n'
                await _send_upstream(writer, body)
            else:
                await _send_upstream(writer, TOOL_CALL_SSE)
        except (ConnectionError, asyncio.IncompleteReadError):
            writer.close()
            await writer.wait_closed()

    upstream_server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = upstream_server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1",
        port=0,
        max_speculative_branches=1,
        prefetch_ready_timeout_seconds=0.5,
        adaptive_gate=AdaptiveSpeculationGate(
            expected_tool_latencies_ms={"pytest": 5000.0},
        ),
        clean_pass_summary=True,
        enable_counterfactual_synthesis=True,
        counterfactual_transition_confidence=0.8,
    ).start()
    try:
        first_head, first_body = await _request(proxy.bound_port, _base_body(), "D1")
        assert b"200 OK" in first_head and b"tool_calls" in first_body
        await asyncio.sleep(0.6)  # establish the long test-tool gap that makes prefetch economic
        failure = (
            "FAILED tests/test_auth.py::test_token - AssertionError\n"
            "1 failed, 4 passed in 0.31s\n"
        )
        failed_head, failed_body = await _request(
            proxy.bound_port, _tool_result(failure), "D1"
        )
        assert b"200 OK" in failed_head and b"next" in failed_body
        assert failure in upstream_tool_bodies

        second_head, second_body = await _request(proxy.bound_port, _base_body(), "D2")
        assert b"200 OK" in second_head and b"tool_calls" in second_body
        await asyncio.wait_for(candidate_started.wait(), timeout=1)

        result_head, result_body = await _request(
            proxy.bound_port, _tool_result(second_output), "D2"
        )
        assert b"200 OK" in result_head and b"next" in result_body
        summary = proxy.coordinator.summary()
        if expected_hit:
            assert summary["speculative_hits"] == 1
            assert upstream_tool_bodies.count("5 passed") == 1  # candidate prefetch only

            # The next request is transformed by the scoped history-rewrite
            # entry so its prefix matches the summary the candidate saw.
            followup = _tool_result(second_output)
            followup["messages"].append({"role": "assistant", "content": "next"})
            followup["messages"].append({"role": "user", "content": "what next?"})
            follow_head, follow_body = await _request(proxy.bound_port, followup, "D2")
            assert b"200 OK" in follow_head and b"next" in follow_body
            assert "5 passed" in upstream_tool_bodies
            assert proxy.coordinator.summary()["session_rewrite_hits"] >= 1
        else:
            assert summary["speculative_hits"] == 0
            assert summary["speculative_misses"] == 1
            assert any(expected_forwarded in body for body in upstream_tool_bodies)
            assert second_output in upstream_tool_bodies
    finally:
        await proxy.close()
        upstream_server.close()
        await upstream_server.wait_closed()
