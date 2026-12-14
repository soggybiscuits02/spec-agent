from __future__ import annotations

import asyncio
import json

import pytest

from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.proxy import OpenAIChatCompletionsProxy, TurnAheadProxyCoordinator
from spec_agent.proxy_turn import ContextualToolCall

AUTH = "Bearer parallel-test"
CALLS = (("call-a", {"path": "a"}), ("call-b", {"path": "b"}), ("call-c", {"path": "c"}))
OUTPUTS = ("result-a", "result-b", "result-c")
TEXT_SSE = b'data: {"choices":[{"delta":{"content":"continued"}}]}\n\ndata: [DONE]\n\n'
ANTHROPIC_TEXT_SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"next","type":"message","role":"assistant","content":[],"model":"test","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"continued"}}\n\n'
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


def _batch_gate() -> AdaptiveSpeculationGate:
    class StableToolEstimateGate(AdaptiveSpeculationGate):
        def record_tool_latency(self, tool_name: str, latency_ms: float) -> None:
            # Keep the declared fixture latency; these tests focus on routing,
            # correlation, and atomic verification rather than fast-tool tuning.
            return None
    return StableToolEstimateGate(default_tool_latency_ms=500.0, known_fast_tools=frozenset())


def test_parallel_gate_uses_frechet_bound_not_independence_product():
    marginal_lcbs = (0.8, 0.7)
    joint_lcb = TurnAheadProxyCoordinator._frechet_joint_lcb(marginal_lcbs)
    assert joint_lcb == pytest.approx(0.5)
    assert joint_lcb != pytest.approx(marginal_lcbs[0] * marginal_lcbs[1])
    assert TurnAheadProxyCoordinator._frechet_joint_lcb((0.2, 0.3)) == 0.0


def _tool_response(protocol: str, count: int = 2) -> bytes:
    if protocol == "openai":
        calls = [
            {"index": index, "id": call_id, "type": "function", "function": {
                "name": "read", "arguments": json.dumps(CALLS[index][1], separators=(",", ":")),
            }}
            for index, (call_id, _) in enumerate(CALLS[:count])
        ]
        body = json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": calls},
                                         "finish_reason": "tool_calls"}]})
        return f"data: {body}\n\ndata: [DONE]\n\n".encode()
    events = [
        ("message_start", {"type": "message_start", "message": {
            "id": "msg", "type": "message", "role": "assistant", "content": [],
            "model": "test", "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0},
        }}),
    ]
    for index, (call_id, args) in enumerate(CALLS[:count]):
        events.append(("content_block_start", {"type": "content_block_start", "index": index,
                      "content_block": {"type": "tool_use", "id": call_id, "name": "read", "input": args}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
    events.extend([
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                            "usage": {"output_tokens": 1}}),
        ("message_stop", {"type": "message_stop"}),
    ])
    return "".join(f"event: {kind}\ndata: {json.dumps(value, separators=(',', ':'))}\n\n"
                   for kind, value in events).encode()


def _base(protocol: str, count: int = 2) -> dict:
    body = {"model": "test", "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "inspect"}]}
    if protocol == "openai":
        body["tools"] = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    else:
        body["tools"] = [{"name": "read", "input_schema": {"type": "object"}}]
    return body


def _result_body(protocol: str, outputs: tuple[str, ...] | None = None,
                 ids: tuple[str, ...] | None = None) -> dict:
    outputs = outputs if outputs is not None else OUTPUTS[:2]
    body = _base(protocol)
    ids = ids or tuple(call_id for call_id, _ in CALLS[:len(outputs)])
    if protocol == "openai":
        body["messages"] = [
            {"role": "user", "content": "inspect"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {
                    "name": "read", "arguments": json.dumps(args, separators=(",", ":")),
                }} for call_id, args in CALLS[:len(ids)]
            ]},
            *({"role": "tool", "tool_call_id": call_id, "content": output}
              for call_id, output in zip(ids, outputs)),
        ]
    else:
        body["messages"] = [
            {"role": "user", "content": "inspect"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": call_id, "name": "read", "input": args}
                for call_id, args in CALLS[:len(ids)]
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": output}
                for call_id, output in zip(ids, outputs)
            ]},
        ]
    return body


class LearningPredictor:
    """Cold abstention followed by deterministic outcomes for exact call keys."""
    def __init__(self):
        self.observations: dict[tuple[str, str], list[str]] = {}

    @staticmethod
    def _key(call: ContextualToolCall) -> tuple[str, str]:
        return call.name, json.dumps(call.arguments, sort_keys=True)

    def observe(self, call: ContextualToolCall, output: str) -> None:
        self.observations.setdefault(self._key(call), []).append(output)

    def posterior_outcomes(self, call: ContextualToolCall, count: int):
        values = self.observations.get(self._key(call), [])
        if not values:
            return []
        return [OutcomePrediction(values[-1], 1.0)]


async def _read_request(reader: asyncio.StreamReader):
    first = await reader.readline()
    headers = {}
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""):
            break
        name, value = line.decode().split(":", 1)
        headers[name.lower()] = value.strip()
    body = await reader.readexactly(int(headers.get("content-length", "0")))
    return first.decode().split()[1], json.loads(body)


async def _respond(writer: asyncio.StreamWriter, body: bytes, protocol: str):
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
                 + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _post(port: int, protocol: str, body: dict):
    path = "/v1/chat/completions" if protocol == "openai" else "/v1/messages"
    encoded = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"POST {path} HTTP/1.1\r\n".encode()
                 + b"Host: localhost\r\nAuthorization: " + AUTH.encode()
                 + b"\r\nContent-Type: application/json\r\n"
                 + f"Content-Length: {len(encoded)}\r\nConnection: close\r\n\r\n".encode() + encoded)
    await writer.drain()
    header = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        header.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    return bytes(header), response


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
async def test_parallel_cold_to_warm_batch_learns_and_splices_only_all_hit(protocol):
    calls = {"tool_turns": 0, "continuations": 0}
    candidate_started = asyncio.Event()
    model = LearningPredictor()

    async def upstream(reader, writer):
        path, payload = await _read_request(reader)
        assert path == ("/v1/chat/completions" if protocol == "openai" else "/v1/messages")
        last = payload["messages"][-1]
        is_result = last.get("role") == "tool" or (
            last.get("role") == "user" and isinstance(last.get("content"), list)
            and any(isinstance(block, dict) and block.get("type") == "tool_result" for block in last["content"])
        )
        if is_result:
            calls["continuations"] += 1
            candidate_started.set()
            await _respond(writer, TEXT_SSE if protocol == "openai" else ANTHROPIC_TEXT_SSE, protocol)
        else:
            calls["tool_turns"] += 1
            await _respond(writer, _tool_response(protocol), protocol)

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        parallel_safe_tools={"read"}, bayesian_model=model,
        max_prefetch_branches=2,
        adaptive_gate=_batch_gate(), prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        _, first = await _post(proxy.bound_port, protocol, _base(protocol))
        assert b"tool_calls" in first if protocol == "openai" else b"tool_use" in first
        _, first_continuation = await _post(proxy.bound_port, protocol, _result_body(protocol))
        assert b"continued" in first_continuation
        assert calls["continuations"] == 1
        assert proxy.coordinator.summary()["prefetch_attempts"] == 0
        assert len(model.observations) == 2

        candidate_started.clear()
        _, second = await _post(proxy.bound_port, protocol, _base(protocol))
        assert b"tool_calls" in second if protocol == "openai" else b"tool_use" in second
        await asyncio.wait_for(candidate_started.wait(), 1)
        _, second_continuation = await _post(proxy.bound_port, protocol, _result_body(protocol))
        assert b"continued" in second_continuation
        assert calls["continuations"] == 2
        assert proxy.coordinator.summary()["speculative_hits"] == 1
        assert proxy.coordinator.summary()["prefetch_attempts"] == 1  # parallel lane stays K=1
        assert proxy.coordinator.summary()["session_rewrites"] == 1
        assert sum(map(len, model.observations.values())) == 4
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_parallel_partial_mismatch_aborts_and_does_not_commit_history_rewrite():
    upstream_continuations = 0
    candidate_started = asyncio.Event()
    model = LearningPredictor()

    async def upstream(reader, writer):
        nonlocal upstream_continuations
        _, payload = await _read_request(reader)
        if payload["messages"][-1].get("role") == "tool":
            upstream_continuations += 1
            candidate_started.set()
            await _respond(writer, TEXT_SSE, "openai")
        else:
            await _respond(writer, _tool_response("openai"), "openai")

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        parallel_safe_tools={"read"}, bayesian_model=model,
        adaptive_gate=_batch_gate(), prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        await _post(proxy.bound_port, "openai", _base("openai"))
        await _post(proxy.bound_port, "openai", _result_body("openai"))
        candidate_started.clear()
        await _post(proxy.bound_port, "openai", _base("openai"))
        await asyncio.wait_for(candidate_started.wait(), 1)
        before = proxy.coordinator.summary()["session_rewrites"]
        partial = _result_body("openai", (OUTPUTS[0], "WRONG"))
        _, response = await _post(proxy.bound_port, "openai", partial)
        assert b"continued" in response
        summary = proxy.coordinator.summary()
        assert upstream_continuations == 3
        assert summary["speculative_hits"] == 0
        assert summary["speculative_misses"] == 1
        assert summary["aborted_branches"] == 1
        assert summary["session_rewrites"] == before == 0
        assert sum(map(len, model.observations.values())) == 4
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("reorder", [True, False])
async def test_parallel_reordered_or_missing_ids_bypass_and_cancel_candidate(reorder):
    upstream_continuations = 0
    candidate_started = asyncio.Event()
    model = LearningPredictor()

    async def upstream(reader, writer):
        nonlocal upstream_continuations
        _, payload = await _read_request(reader)
        if payload["messages"][-1].get("role") == "tool":
            upstream_continuations += 1
            candidate_started.set()
            await _respond(writer, TEXT_SSE, "openai")
        else:
            await _respond(writer, _tool_response("openai"), "openai")

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        parallel_safe_tools={"read"}, bayesian_model=model,
        adaptive_gate=_batch_gate(), prefetch_ready_timeout_seconds=0.5,
    ).start()
    try:
        await _post(proxy.bound_port, "openai", _base("openai"))
        await _post(proxy.bound_port, "openai", _result_body("openai"))
        candidate_started.clear()
        await _post(proxy.bound_port, "openai", _base("openai"))
        await asyncio.wait_for(candidate_started.wait(), 1)
        if reorder:
            body = _result_body("openai", (OUTPUTS[1], OUTPUTS[0]), ("call-b", "call-a"))
        else:
            body = _result_body("openai", (OUTPUTS[0],), ("call-a",))
        _, response = await _post(proxy.bound_port, "openai", body)
        assert b"continued" in response
        summary = proxy.coordinator.summary()
        assert upstream_continuations == 3
        assert summary["speculative_hits"] == 0
        assert summary["speculative_misses"] == 1
        assert summary["aborted_branches"] == 1
        assert summary["session_rewrites"] == 0
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_parallel_allowlist_and_max_batch_gate_reject_prefetch():
    upstream_calls = 0

    async def upstream(reader, writer):
        nonlocal upstream_calls
        upstream_calls += 1
        _, _payload = await _read_request(reader)
        await _respond(writer, _tool_response("openai", count=3), "openai")

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    model = LearningPredictor()
    for index, (_call_id, args) in enumerate(CALLS):
        model.observe(ContextualToolCall("read", args, "warm"), OUTPUTS[index])
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        max_parallel_tools=2, parallel_safe_tools={"read"}, bayesian_model=model,
        adaptive_gate=_batch_gate(),
    ).start()
    try:
        _, response = await _post(proxy.bound_port, "openai", _base("openai", count=3))
        assert b"tool_calls" in response
        assert proxy.coordinator.summary()["prefetch_attempts"] == 0
        assert upstream_calls == 1
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = server.sockets[0].getsockname()[1]
    model = LearningPredictor()
    for index, (_call_id, args) in enumerate(CALLS[:2]):
        model.observe(ContextualToolCall("read", args, "warm"), OUTPUTS[index])
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        parallel_safe_tools=set(), bayesian_model=model,
        adaptive_gate=_batch_gate(),
    ).start()
    try:
        await _post(proxy.bound_port, "openai", _base("openai"))
        assert proxy.coordinator.summary()["prefetch_attempts"] == 0
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()
