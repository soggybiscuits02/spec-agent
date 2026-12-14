from __future__ import annotations

import asyncio
import json

import pytest

from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall


class BimodalPredictor:
    def observe(self, _call: ContextualToolCall, _output: str) -> None:
        pass

    def posterior_outcomes(self, _call: ContextualToolCall, top_k: int = 1):
        return [OutcomePrediction("PASS", 0.55), OutcomePrediction("FAIL_A", 0.45)][:top_k]


class StableProfileGate(AdaptiveSpeculationGate):
    def record_tool_latency(self, _tool_name: str, _latency_ms: float) -> None:
        pass

    def record_telemetry(self, _tool_name: str, **_kwargs) -> None:
        pass


def _event(turn: int, output: str | None = None) -> bytes:
    if output is None:
        item = {
            "id": f"fc_{turn}", "type": "function_call", "call_id": f"call_{turn}",
            "name": "test_suite", "arguments": '{"suite":"current"}',
        }
        payload = {"type": "response.completed", "response": {
            "id": f"resp_tool_{turn}", "object": "response", "status": "completed", "output": [item],
        }}
    else:
        payload = {"type": "response.completed", "response": {
            "id": f"resp_after_{output}", "object": "response", "status": "completed", "output": [{
                "id": f"msg_after_{output}", "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": f"continued from {output}"}],
            }],
        }}
    return b"event: response.completed\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


async def _read_request(reader: asyncio.StreamReader):
    request_line = await reader.readline()
    headers = {}
    while True:
        line = await reader.readline()
        if line in (b"\r\n", b"\n", b""):
            break
        name, value = line.decode().split(":", 1)
        headers[name.lower()] = value.strip()
    body = json.loads(await reader.readexactly(int(headers.get("content-length", "0"))))
    return request_line.decode().split()[1], body


async def _send_sse(writer: asyncio.StreamWriter, data: bytes):
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
        + str(len(data)).encode() + b"\r\nConnection: close\r\n\r\n" + data
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _post(port: int, body: dict):
    encoded = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
        b"Authorization: Bearer multi-branch-test\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(encoded)}\r\nConnection: close\r\n\r\n".encode() + encoded
    )
    await writer.drain()
    headers = bytearray()
    while True:
        line = await reader.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
        headers.extend(line)
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    return bytes(headers), response


async def _run_trace(max_branches: int, actual_outputs: list[str]):
    upstream_outputs: list[str] = []

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            _, body = await _read_request(reader)
            items = body.get("input", [])
            if items and isinstance(items[-1], dict) and items[-1].get("type") == "function_call_output":
                output = items[-1]["output"]
                upstream_outputs.append(output)
                await _send_sse(writer, _event(0, output))
                return
            turn = 0
            for item in reversed(items):
                if isinstance(item, dict) and item.get("role") == "user":
                    text = item.get("content", "")
                    if isinstance(text, str) and text.startswith("turn:"):
                        turn = int(text.split(":", 1)[1])
                        break
            await _send_sse(writer, _event(turn))
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = int(server.sockets[0].getsockname()[1])
    gate = StableProfileGate(
        default_tool_latency_ms=1000, prediction_latency_ms=1,
        continuation_latency_ms=100, rollback_latency_ms=100,
        known_fast_tools=frozenset(),
    )
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        bayesian_model=BimodalPredictor(), adaptive_gate=gate,
        max_prefetch_branches=max_branches, prefetch_ready_timeout_seconds=0.5,
        max_concurrent_prefetches=4,
    ).start()
    history: list[dict] = []
    try:
        for turn, actual_output in enumerate(actual_outputs):
            history.append({"role": "user", "content": f"turn:{turn}"})
            head, response = await _post(proxy.bound_port, {
                "model": "local-test", "stream": True, "max_output_tokens": 32,
                "input": json.loads(json.dumps(history)),
            })
            assert b"200 OK" in head and b"function_call" in response
            call = {
                "id": f"fc_{turn}", "type": "function_call", "call_id": f"call_{turn}",
                "name": "test_suite", "arguments": '{"suite":"current"}',
            }
            result_history = json.loads(json.dumps(history)) + [
                call,
                {"type": "function_call_output", "call_id": f"call_{turn}", "output": actual_output},
            ]
            head, response = await _post(proxy.bound_port, {
                "model": "local-test", "stream": True, "max_output_tokens": 32,
                "input": result_history,
            })
            assert b"200 OK" in head
            assert f"continued from {actual_output}".encode() in response
            history = result_history + [{
                "id": f"msg_after_{actual_output}", "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": f"continued from {actual_output}"}],
            }]
        summary = proxy.coordinator.summary()
        return summary, proxy.coordinator.budget.wasted_branches, upstream_outputs
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_single_tool_bimodal_prefetch_recovers_hits_and_charges_sibling_cost():
    outputs = ["PASS", "FAIL_A"] * 6
    single, single_waste, _ = await _run_trace(1, outputs)
    multi, multi_waste, _ = await _run_trace(2, outputs)

    assert single["prefetch_attempts"] == len(outputs)
    assert single["speculative_hits"] == len(outputs) // 2
    assert single["speculative_misses"] == len(outputs) // 2
    assert single["aborted_branches"] == len(outputs) // 2
    assert single_waste == len(outputs) // 2

    assert multi["prefetch_attempts"] == 2 * len(outputs)
    assert multi["speculative_hits"] == len(outputs)
    assert multi["speculative_misses"] == 0
    assert multi["aborted_branches"] == len(outputs)
    assert multi_waste == len(outputs)


def test_proxy_gate_can_select_two_branches_for_bimodal_posterior():
    gate = AdaptiveSpeculationGate(
        default_tool_latency_ms=1000, prediction_latency_ms=1,
        continuation_latency_ms=100, rollback_latency_ms=100,
        known_fast_tools=frozenset(),
    )
    outcomes = [OutcomePrediction("PASS", 0.55), OutcomePrediction("FAIL_A", 0.45)]
    one = gate.choose_branch_width(
        "test_suite", outcomes, max_branches=1, compute_units_per_branch=[1.0, 1.0],
    )
    two = gate.choose_branch_width(
        "test_suite", outcomes, max_branches=2, compute_units_per_branch=[1.0, 1.0],
    )
    assert one.branch_width == 1
    assert two.branch_width == 2


@pytest.mark.asyncio
async def test_no_bimodal_candidate_match_charges_all_branches_and_falls_back():
    summary, budget_waste, upstream_outputs = await _run_trace(2, ["OTHER"])
    assert summary["prefetch_attempts"] == 2
    assert summary["speculative_hits"] == 0
    assert summary["speculative_misses"] == 1
    assert summary["aborted_branches"] == 2
    assert budget_waste == 2
    assert "OTHER" in upstream_outputs
