from __future__ import annotations

import asyncio
import json
from collections import Counter

import pytest

from spec_agent.core.controller import TurnSpeculationController
from spec_agent.core.verifier import VerificationGate
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall
from spec_agent.tools.canonicalize import canonicalize_pytest_output

TOOL_OUTPUT = '{"value":"learned"}'
TOOL_ID = "call_lookup"
TOOL_SSE = (
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_lookup","type":"function","function":{"name":"lookup","arguments":"{\\"key\\":\\"x\\"}"}}]},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    'data: [DONE]\n\n'
).encode()


def _base_request() -> dict[str, object]:
    return {
        "model": "test-model",
        "stream": True,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "look up x"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    }


def _tool_result_request(output: str = TOOL_OUTPUT) -> dict[str, object]:
    body = _base_request()
    body["messages"] = [
        {"role": "user", "content": "look up x"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": TOOL_ID,
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"key":"x"}'},
            }],
        },
        {"role": "tool", "tool_call_id": TOOL_ID, "content": output},
    ]
    return body


def _http_request(port: int, body: dict[str, object], path: str = "/v1/chat/completions"):
    async def run():
        payload = json.dumps(body, separators=(",", ":")).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            f"POST {path} HTTP/1.1\r\n".encode()
            + b"Host: 127.0.0.1\r\nAuthorization: Bearer test-key\r\n"
            b"Content-Type: application/json\r\n"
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
        body_bytes = await reader.read()
        writer.close()
        await writer.wait_closed()
        return bytes(head), body_bytes

    return run()


async def _read_head(reader: asyncio.StreamReader) -> bytes:
    result = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        result.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    return bytes(result)


async def _write_response(writer: asyncio.StreamWriter, body: bytes) -> None:
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _learn_model(
    proxy: OpenAIChatCompletionsProxy,
    count: int = 3,
    output: str = TOOL_OUTPUT,
) -> None:
    context = await proxy.coordinator._context_key([
        ("Authorization", "Bearer test-key"),
    ])
    call = ContextualToolCall("lookup", {"key": "x"}, context)
    for _ in range(count):
        proxy.coordinator.model.observe(call, output)


@pytest.mark.asyncio
async def test_cold_to_warm_learning_enables_verified_turn_ahead_hit():
    counts: Counter[str] = Counter()

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            await reader.readline()
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                name, value = line.decode().split(":", 1)
                headers[name.lower()] = value.strip()
            payload = json.loads(await reader.readexactly(int(headers["content-length"])))
            if any(message.get("role") == "tool" for message in payload.get("messages", [])):
                counts["continuation"] += 1
                await _write_response(writer, b'data: {"choices":[{"delta":{"content":"next"}}]}\n\ndata: [DONE]\n\n')
            else:
                counts["assistant"] += 1
                await _write_response(writer, TOOL_SSE)
        except (ConnectionError, asyncio.IncompleteReadError):
            writer.close()
            await writer.wait_closed()

    class RecordingVerifier(VerificationGate):
        def __init__(self):
            self.calls = 0

        def verify(self, predicted, actual, mode="exact", **kwargs):
            self.calls += 1
            return VerificationGate.verify(predicted, actual, mode=mode, **kwargs)

    verifier = RecordingVerifier()
    controller = TurnSpeculationController(verifier=verifier)
    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        prefetch_ready_timeout_seconds=0.5,
        turn_controller=controller,
    ).start()
    try:
        for _ in range(5):
            head, body = await asyncio.wait_for(_http_request(proxy.bound_port, _base_request()), 2)
            assert b"200 OK" in head and b"tool_calls" in body
            await asyncio.sleep(0.55)  # model a non-trivial tool/harness gap
            head, body = await asyncio.wait_for(
                _http_request(proxy.bound_port, _tool_result_request()), 3
            )
            assert b"200 OK" in head and b"next" in body
        assert counts["assistant"] == 5
        summary = proxy.coordinator.summary()
        assert summary["speculative_hits"] >= 1
        assert counts["continuation"] - summary["speculative_hits"] == 3
        assert proxy.coordinator.turn_controller is controller
        assert verifier.calls >= summary["speculative_hits"]
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_verified_hit_replays_buffered_sse_and_continues_live_stream():
    first = b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
    second = b'data: {"choices":[{"delta":{"content":"second"}}]}\n\ndata: [DONE]\n\n'
    candidate_started = asyncio.Event()
    release_tail = asyncio.Event()
    continuation_count = 0

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal continuation_count
        try:
            await reader.readline()
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                name, value = line.decode().split(":", 1)
                headers[name.lower()] = value.strip()
            payload = json.loads(await reader.readexactly(int(headers["content-length"])))
            if any(message.get("role") == "tool" for message in payload.get("messages", [])):
                continuation_count += 1
                candidate_started.set()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    + f"Content-Length: {len(first) + len(second)}\r\nConnection: close\r\n\r\n".encode()
                    + first
                )
                await writer.drain()
                await release_tail.wait()
                writer.write(second)
                await writer.drain()
                writer.close()
                await writer.wait_closed()
            else:
                await _write_response(writer, TOOL_SSE)
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.CancelledError):
            writer.close()

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        await _learn_model(proxy)
        head, body = await asyncio.wait_for(_http_request(proxy.bound_port, _base_request()), 2)
        assert b"200 OK" in head and b"tool_calls" in body
        await asyncio.wait_for(candidate_started.wait(), 1)

        payload = json.dumps(_tool_result_request(), separators=(",", ":")).encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.bound_port)
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Authorization: Bearer test-key\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
            + payload
        )
        await writer.drain()
        response_head = await asyncio.wait_for(_read_head(reader), 1)
        assert b"200 OK" in response_head
        replayed = await asyncio.wait_for(reader.readexactly(len(first)), 1)
        assert replayed == first
        release_tail.set()
        remainder = await asyncio.wait_for(reader.read(), 1)
        assert remainder == second
        assert continuation_count == 1
        assert proxy.coordinator.summary()["speculative_hits"] == 1
        writer.close()
        await writer.wait_closed()
    finally:
        release_tail.set()
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_mismatched_tool_output_aborts_candidate_and_uses_real_upstream():
    candidate_started = asyncio.Event()
    candidate_closed = asyncio.Event()
    continuation_count = 0

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        nonlocal continuation_count
        try:
            await reader.readline()
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                name, value = line.decode().split(":", 1)
                headers[name.lower()] = value.strip()
            payload = json.loads(await reader.readexactly(int(headers["content-length"])))
            tool_messages = [message for message in payload.get("messages", []) if message.get("role") == "tool"]
            if tool_messages and tool_messages[-1].get("content") == TOOL_OUTPUT:
                continuation_count += 1
                candidate_started.set()
                try:
                    await reader.read()
                finally:
                    candidate_closed.set()
                return
            if tool_messages:
                continuation_count += 1
                await _write_response(writer, b'data: {"choices":[{"delta":{"content":"next"}}]}\n\ndata: [DONE]\n\n')
                return
            await _write_response(writer, TOOL_SSE)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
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
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        await _learn_model(proxy)
        head, body = await asyncio.wait_for(_http_request(proxy.bound_port, _base_request()), 2)
        assert b"200 OK" in head and b"tool_calls" in body
        await asyncio.wait_for(candidate_started.wait(), 1)

        head, body = await asyncio.wait_for(
            _http_request(proxy.bound_port, _tool_result_request('{"value":"intervened"}')), 2
        )
        assert b"200 OK" in head and b"next" in body
        assert continuation_count == 2  # candidate plus the real mismatching request
        assert proxy.coordinator.summary()["speculative_hits"] == 0
        assert proxy.coordinator.summary()["speculative_misses"] == 1
        await asyncio.wait_for(candidate_closed.wait(), 1)
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()
