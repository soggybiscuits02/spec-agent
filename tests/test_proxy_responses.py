from __future__ import annotations

import asyncio
import json

import pytest

from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall, ResponsesAPIResponseObserver, canonical_digest
from spec_agent.proxy_formats import OPENAI_RESPONSES_FORMAT

CALL_ID = "call_responses_1"
CALL_ITEM = {"id": "fc_responses_1", "type": "function_call", "call_id": CALL_ID,
             "name": "lookup", "arguments": '{"key":"x"}'}
OUTPUT = "response-result"
TOOL_EVENT = (
    "event: response.output_item.done\ndata: "
    + json.dumps({"type": "response.output_item.done", "output_index": 0, "item": CALL_ITEM}, separators=(",", ":"))
    + "\n\n"
    + "event: response.completed\ndata: "
    + json.dumps({"type": "response.completed", "response": {
        "id": "resp_tool", "object": "response", "status": "completed", "output": [CALL_ITEM],
    }}, separators=(",", ":"))
    + "\n\n"
).encode()
CONTINUATION = (
    b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_next","object":"response","status":"completed","output":[{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"output_text","text":"continued"}]}]}}\n\n'
)


class LearningPredictor:
    def __init__(self):
        self.values: dict[str, str] = {}
        self.observed = 0

    def observe(self, call: ContextualToolCall, output: str):
        self.values[json.dumps(call.arguments, sort_keys=True)] = output
        self.observed += 1

    def posterior_outcomes(self, call: ContextualToolCall, count: int):
        value = self.values.get(json.dumps(call.arguments, sort_keys=True))
        return [OutcomePrediction(value, 1.0)] if value is not None else []


class StableGate(AdaptiveSpeculationGate):
    def record_tool_latency(self, tool_name: str, latency_ms: float) -> None:
        return None


def _body() -> dict:
    return {
        "model": "test-model", "stream": True, "max_output_tokens": 32,
        "input": [{"role": "user", "content": "look up x"}],
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
    }


def _tool_result(output: str = OUTPUT) -> dict:
    body = _body()
    body["input"] = [
        {"role": "user", "content": "look up x"},
        CALL_ITEM,
        {"type": "function_call_output", "call_id": CALL_ID, "output": output},
    ]
    return body


async def _read_request(reader: asyncio.StreamReader):
    line = await reader.readline()
    headers = {}
    while True:
        item = await reader.readline()
        if item in (b"\r\n", b"\n", b""):
            break
        name, value = item.decode().split(":", 1)
        headers[name.lower()] = value.strip()
    body = await reader.readexactly(int(headers.get("content-length", "0")))
    return line.decode().split()[1], json.loads(body)


async def _respond(writer: asyncio.StreamWriter, body: bytes):
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
                 + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _post(port: int, body: dict):
    encoded = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"POST /v1/responses HTTP/1.1\r\n".encode()
                 + b"Host: localhost\r\nAuthorization: Bearer responses-test\r\n"
                 + b"Content-Type: application/json\r\n"
                 + f"Content-Length: {len(encoded)}\r\nConnection: close\r\n\r\n".encode() + encoded)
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


def test_responses_sse_observer_requires_completed_and_preserves_full_output_prefix():
    observer = ResponsesAPIResponseObserver(stream_requested=True)
    observer.feed(TOOL_EVENT)
    turn = observer.finish("text/event-stream")
    assert turn is not None
    assert turn.tool_call_id == CALL_ID
    assert turn.call.name == "lookup"
    assert turn.call.arguments == {"key": "x"}
    assert turn.assistant_message == [CALL_ITEM]

    json_observer = ResponsesAPIResponseObserver(stream_requested=False)
    json_observer.feed(json.dumps({"status": "completed", "output": [CALL_ITEM]}).encode())
    json_turn = json_observer.finish("application/json")
    assert json_turn is not None and json_turn.tool_call_id == CALL_ID

    incomplete = ResponsesAPIResponseObserver(stream_requested=True)
    incomplete.feed(("event: response.output_item.done\ndata: "
                     + json.dumps({"type": "response.output_item.done", "output_index": 0, "item": CALL_ITEM})
                     + "\n\n").encode())
    assert incomplete.finish("text/event-stream") is None

    mismatched = ResponsesAPIResponseObserver(stream_requested=True)
    event = TOOL_EVENT.replace(b'"call_id":"call_responses_1"', b'"call_id":"wrong_call"', 1)
    mismatched.feed(event)
    assert mismatched.finish("text/event-stream") is None


@pytest.mark.asyncio
async def test_responses_stateless_cold_learning_then_exact_prefetch_hit():
    upstream_counts = {"continuation": 0}
    model = LearningPredictor()

    async def upstream(reader, writer):
        path, payload = await _read_request(reader)
        assert path == "/v1/responses"
        if payload.get("input", []) and payload["input"][-1].get("type") == "function_call_output":
            upstream_counts["continuation"] += 1
            await _respond(writer, CONTINUATION)
        else:
            await _respond(writer, TOOL_EVENT)

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        bayesian_model=model,
        adaptive_gate=StableGate(default_tool_latency_ms=500, known_fast_tools=frozenset()),
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        head, first = await _post(proxy.bound_port, _body())
        assert b"200 OK" in head and b"response.completed" in first
        head, first_continuation = await _post(proxy.bound_port, _tool_result())
        assert b"200 OK" in head and b"continued" in first_continuation
        assert upstream_counts["continuation"] == 1
        assert model.observed == 1

        _, second = await _post(proxy.bound_port, _body())
        assert b"response.completed" in second
        # Candidate request reaches upstream before the tool-result turn.
        for _ in range(100):
            if upstream_counts["continuation"] == 2:
                break
            await asyncio.sleep(0.01)
        assert upstream_counts["continuation"] == 2
        head, second_continuation = await _post(proxy.bound_port, _tool_result())
        assert b"200 OK" in head and b"continued" in second_continuation
        assert upstream_counts["continuation"] == 2
        assert proxy.coordinator.summary()["speculative_hits"] == 1
        assert proxy.coordinator.summary()["session_rewrites"] == 1
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("state_key", ["previous_response_id", "conversation", "conversation_id"])
async def test_responses_server_managed_state_bypasses_observation_and_prefetch(state_key):
    requests = 0
    async def upstream(reader, writer):
        nonlocal requests
        requests += 1
        await _read_request(reader)
        await _respond(writer, TOOL_EVENT)

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
    ).start()
    try:
        body = _body()
        body[state_key] = "server_state"
        head, response = await _post(proxy.bound_port, body)
        assert b"200 OK" in head and b"response.completed" in response
        assert requests == 1
        assert proxy.coordinator.summary()["turns_observed"] == 0
        assert proxy.coordinator.summary()["prefetch_attempts"] == 0
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


def test_responses_history_rewrite_requires_exact_preceding_input_prefix():
    prefix = [{"role": "user", "content": "look up x"}, CALL_ITEM]
    prefix_digest = canonical_digest(prefix)
    request = {"input": prefix + [
        {"type": "function_call_output", "call_id": CALL_ID, "output": "volatile"},
        {"role": "user", "content": "next turn"},
        CALL_ITEM,
        {"type": "function_call_output", "call_id": CALL_ID, "output": "volatile"},
    ]}
    assert OPENAI_RESPONSES_FORMAT.rewrite_history_results(
        request, (CALL_ID,), prefix_digest, ("stable",)
    )
    assert request["input"][2]["output"] == "stable"
    assert request["input"][-1]["output"] == "volatile"

    wrong_prefix = {"input": [{"role": "user", "content": "different"}, CALL_ITEM,
                               {"type": "function_call_output", "call_id": CALL_ID, "output": "volatile"}]}
    before = json.dumps(wrong_prefix, sort_keys=True)
    assert not OPENAI_RESPONSES_FORMAT.rewrite_history_results(
        wrong_prefix, (CALL_ID,), prefix_digest, ("stable",)
    )
    assert json.dumps(wrong_prefix, sort_keys=True) == before
