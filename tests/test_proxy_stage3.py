from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

import pytest

from spec_agent.cli import main
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall
from spec_agent.tools.canonicalize import canonicalize_pytest_output

AUTH = "Bearer stage3-key"
TOOL_ID = "call_lookup"
TOOL_OUTPUT = '{"value":"learned"}'
RAW_PYTEST_JSON = '{"output":"23 passed in 0.24s\\n","exit_code":0}'
CANONICAL_PYTEST_JSON = '{"exit_code":0,"output":"23 passed\\n"}'
OPENAI_TOOL_SSE = (
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_lookup","type":"function","function":{"name":"lookup","arguments":"{\\"key\\":\\"x\\"}"}}]},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    'data: [DONE]\n\n'
).encode()
OPENAI_CONTINUATION_SSE = b'data: {"choices":[{"delta":{"content":"continued"}}]}\n\ndata: [DONE]\n\n'


def _openai_base() -> dict[str, object]:
    return {
        "model": "test-model",
        "stream": True,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "look up x"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    }


def _openai_tool_result(output: str) -> dict[str, object]:
    body = _openai_base()
    body["messages"] = [
        {"role": "user", "content": "look up x"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": TOOL_ID,
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"key":"x"}'},
        }]},
        {"role": "tool", "tool_call_id": TOOL_ID, "content": output},
    ]
    return body


async def _read_http_request(reader: asyncio.StreamReader) -> tuple[str, dict[str, str], dict[str, object]]:
    line = await reader.readline()
    headers: dict[str, str] = {}
    while True:
        header = await reader.readline()
        if header in (b"\r\n", b"\n", b""):
            break
        name, value = header.decode("latin-1").split(":", 1)
        headers[name.lower()] = value.strip()
    body = await reader.readexactly(int(headers.get("content-length", "0")))
    return line.decode().split(" ")[1], headers, json.loads(body)


async def _write_http_sse(writer: asyncio.StreamWriter, body: bytes) -> None:
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _post(port: int, path: str, body: dict[str, object]) -> tuple[bytes, bytes]:
    payload = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        f"POST {path} HTTP/1.1\r\n".encode()
        + b"Host: localhost\r\n"
        + f"Authorization: {AUTH}\r\nContent-Type: application/json\r\n".encode()
        + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
        + payload
    )
    await writer.drain()
    head = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        head.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    response_body = await reader.read()
    writer.close()
    await writer.wait_closed()
    return bytes(head), response_body


async def _prelearn(proxy: OpenAIChatCompletionsProxy, output: str, count: int = 3) -> None:
    context = await proxy.coordinator._context_key([("Authorization", AUTH)])
    call = ContextualToolCall("lookup", {"key": "x"}, context)
    for _ in range(count):
        proxy.coordinator.model.observe(call, output)


def test_pytest_canonicalizer_handles_json_and_multiline_harness_envelopes():
    assert canonicalize_pytest_output(RAW_PYTEST_JSON) == CANONICAL_PYTEST_JSON
    assert canonicalize_pytest_output(
        "Exit code: 0\nStdout:\nwarning retained\n23 passed in 0.24s\n"
    ) == "Exit code: 0\nStdout:\nwarning retained\n23 passed\n"
    failed = '{"stdout":"1 failed in 0.24s\\n","returncode":1}'
    assert canonicalize_pytest_output(failed) == failed
    nonzero_header = "Exit code: 2\nStdout:\n23 passed in 0.24s\n"
    assert canonicalize_pytest_output(nonzero_header) == nonzero_header
    failure_line = "FAILED test_x.py::test_y\n23 passed in 0.24s\n"
    assert canonicalize_pytest_output(failure_line) == failure_line


@pytest.mark.asyncio
async def test_accepted_hit_rewrites_historical_tool_content_on_turn_t_plus_two():
    captured: list[dict[str, object]] = []
    candidate_started = asyncio.Event()

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        path, _headers, payload = await _read_http_request(reader)
        assert path == "/v1/chat/completions"
        messages = payload.get("messages", [])
        if messages and messages[-1].get("role") == "tool":
            candidate_started.set()
            await _write_http_sse(writer, OPENAI_CONTINUATION_SSE)
        elif any(message.get("role") == "tool" for message in messages):
            captured.append(payload)
            await _write_http_sse(writer, OPENAI_CONTINUATION_SSE)
        else:
            await _write_http_sse(writer, OPENAI_TOOL_SSE)

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        await _prelearn(proxy, CANONICAL_PYTEST_JSON)
        head, response = await asyncio.wait_for(
            _post(proxy.bound_port, "/v1/chat/completions", _openai_base()), 2
        )
        assert b"200 OK" in head and b"tool_calls" in response
        await asyncio.wait_for(candidate_started.wait(), 1)

        head, response = await asyncio.wait_for(
            _post(proxy.bound_port, "/v1/chat/completions", _openai_tool_result(RAW_PYTEST_JSON)), 2
        )
        assert b"200 OK" in head and b"continued" in response
        assert proxy.coordinator.summary()["speculative_hits"] == 1
        assert proxy.coordinator.summary()["session_rewrites"] == 1

        next_turn = _openai_tool_result(RAW_PYTEST_JSON)
        next_turn["messages"] = list(next_turn["messages"]) + [
            {"role": "assistant", "content": "continued"},
            {"role": "user", "content": "what next?"},
        ]
        head, response = await asyncio.wait_for(
            _post(proxy.bound_port, "/v1/chat/completions", next_turn), 2
        )
        assert b"200 OK" in head and b"continued" in response
        forwarded_tool = next(
            message for message in captured[-1]["messages"] if message.get("role") == "tool"
        )
        assert forwarded_tool["content"] == CANONICAL_PYTEST_JSON
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


ANTHROPIC_TOOL_EVENTS = [
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_test", "type": "message", "role": "assistant", "content": [],
        "model": "test-model", "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                              "content_block": {"type": "tool_use", "id": TOOL_ID, "name": "lookup", "input": {}}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                              "delta": {"type": "input_json_delta", "partial_json": '{"key":"x"}'}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                        "usage": {"output_tokens": 1}}),
    ("message_stop", {"type": "message_stop"}),
]
ANTHROPIC_TOOL_SSE = "".join(
    f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
    for event, data in ANTHROPIC_TOOL_EVENTS
).encode()
ANTHROPIC_TEXT_SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_next","type":"message","role":"assistant","content":[],"model":"test-model","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":0}}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"continued"}}\n\n'
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


@pytest.mark.asyncio
async def test_anthropic_messages_tool_use_result_and_sse_hit():
    continuation_requests = 0

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal continuation_requests
        path, _headers, payload = await _read_http_request(reader)
        assert path == "/v1/messages"
        messages = payload.get("messages", [])
        last = messages[-1] if messages else {}
        blocks = last.get("content", []) if isinstance(last, dict) else []
        if last.get("role") == "user" and any(
            block.get("type") == "tool_result" for block in blocks if isinstance(block, dict)
        ):
            continuation_requests += 1
            await _write_http_sse(writer, ANTHROPIC_TEXT_SSE)
        else:
            await _write_http_sse(writer, ANTHROPIC_TOOL_SSE)

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    base = {
        "model": "test-model", "stream": True, "max_tokens": 32,
        "messages": [{"role": "user", "content": "look up x"}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
    }
    try:
        await _prelearn(proxy, TOOL_OUTPUT)
        head, response = await asyncio.wait_for(_post(proxy.bound_port, "/v1/messages", base), 2)
        assert b"200 OK" in head and b"content_block_start" in response

        actual = dict(base)
        actual["messages"] = [
            {"role": "user", "content": "look up x"},
            {"role": "assistant", "content": [{
                "type": "tool_use", "id": TOOL_ID, "name": "lookup", "input": {"key": "x"},
            }]},
            {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": TOOL_ID, "content": TOOL_OUTPUT,
            }]},
        ]
        head, response = await asyncio.wait_for(_post(proxy.bound_port, "/v1/messages", actual), 2)
        assert b"200 OK" in head and b"continued" in response
        assert continuation_requests == 1  # only the prefetched continuation reached upstream
        assert proxy.coordinator.summary()["speculative_hits"] == 1
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_prefetch_ttl_reaper_cancels_unclaimed_stream_and_records_waste():
    candidate_started = asyncio.Event()
    candidate_closed = asyncio.Event()

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        _path, _headers, payload = await _read_http_request(reader)
        messages = payload.get("messages", [])
        try:
            if messages and messages[-1].get("role") == "tool":
                candidate_started.set()
                try:
                    await reader.read()
                finally:
                    candidate_closed.set()
                return
            await _write_http_sse(writer, OPENAI_TOOL_SSE)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        prefetch_ttl_ms=50,
    ).start()
    try:
        await _prelearn(proxy, TOOL_OUTPUT)
        head, _response = await asyncio.wait_for(
            _post(proxy.bound_port, "/v1/chat/completions", _openai_base()), 2
        )
        assert b"200 OK" in head
        await asyncio.wait_for(candidate_started.wait(), 1)
        await asyncio.wait_for(candidate_closed.wait(), 1)
        assert proxy.coordinator.summary()["aborted_branches"] == 1
        assert proxy.coordinator.budget.metrics()["wasted_branches"] == 1
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


def test_wrap_protocols_set_expected_base_url_and_optional_summary(capsys):
    anthropic_check = (
        "import os; assert os.environ['ANTHROPIC_BASE_URL'].startswith('http://127.0.0.1:')"
    )
    result = main([
        "wrap", "--upstream", "http://127.0.0.1:1/v1", "--protocol", "anthropic",
        "--summary", "--", sys.executable, "-c", anthropic_check,
    ])
    assert result == 0
    output = capsys.readouterr().err
    assert "spec-agent summary:" in output
    assert '"prefetch_attempts":0' in output

    auto_check = (
        "import os; assert os.environ['OPENAI_BASE_URL'] == os.environ['ANTHROPIC_BASE_URL']"
    )
    assert main([
        "wrap", "--upstream", "http://127.0.0.1:1/v1", "--protocol", "auto",
        "--", sys.executable, "-c", auto_check,
    ]) == 0
