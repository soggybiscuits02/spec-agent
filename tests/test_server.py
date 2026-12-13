from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

from spec_agent.server import SpecAgentHTTPServer


@dataclass
class Decision:
    should_speculate: bool = False
    branch_width: int = 0


class FakeEngine:
    def __init__(self):
        self.last_step_metrics = {
            "elapsed_seconds": 0.01,
            "predictor_observation_error": "/home/private/repository secret details",
        }
        self.episode_budget_controller = None
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def execute_step_adaptive(self, history, _executor):
        self.started.set()
        await self.release.wait()
        return history + [{"role": "assistant", "content": "ok"}], 0.01, None, Decision()

    async def execute_step_speculative(self, history, _executor):
        return history, 0.01, True

    async def execute_step_sequential(self, history, _executor):
        return history, 0.01


async def request(port: int, raw: bytes) -> tuple[int, dict]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(raw)
    await writer.drain()
    status = int((await reader.readline()).split()[1])
    headers = {}
    while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
        key, value = line.decode().split(":", 1)
        headers[key.lower()] = value.strip()
    body = await reader.readexactly(int(headers["content-length"]))
    writer.close()
    await writer.wait_closed()
    return status, json.loads(body)


def wire(method: str, path: str, payload: bytes = b"", *, token: str = "secret", extra: bytes = b"") -> bytes:
    return (
        f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\n".encode()
        + extra
        + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
        + payload
    )


def test_gateway_auth_health_and_pre_read_payload_limit():
    async def run():
        engine = FakeEngine()
        app = await SpecAgentHTTPServer(
            engine, object(), bearer_token="secret", max_request_bytes=32,
        ).start()
        port = app.sockets[0].getsockname()[1]
        try:
            status, payload = await request(port, wire("GET", "/v1/health", token="wrong"))
            assert status == 401
            assert payload == {"error": "unauthorized"}
            status, payload = await request(port, wire("GET", "/v1/health"))
            assert status == 200 and payload["status"] == "ok"
            status, payload = await request(port, wire("GET", "/v1/budget"))
            assert status == 200 and payload == {"budget": None}
            # Only headers are sent: 413 must be decided before the server waits for body bytes.
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                b"POST /v1/step HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\n"
                b"Content-Length: 33\r\n\r\n"
            )
            await writer.drain()
            assert int((await asyncio.wait_for(reader.readline(), 1)).split()[1]) == 413
            writer.close()
            await writer.wait_closed()
        finally:
            await app.close()

    asyncio.run(run())


def test_gateway_step_returns_structured_result_and_limits_concurrency():
    async def run():
        engine = FakeEngine()
        app = await SpecAgentHTTPServer(
            engine, object(), bearer_token="secret", max_concurrent_steps=1,
        ).start()
        port = app.sockets[0].getsockname()[1]
        payload = json.dumps({"history": [], "mode": "adaptive"}).encode()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(wire("POST", "/v1/step", payload))
            await writer.drain()
            await asyncio.wait_for(engine.started.wait(), 1)
            status, result = await request(port, wire("POST", "/v1/step", payload))
            assert status == 429
            assert "history" not in result
            engine.release.set()
            status_line = await asyncio.wait_for(reader.readline(), 1)
            assert int(status_line.split()[1]) == 200
            response_headers = {}
            while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
                key, value = line.decode().split(":", 1)
                response_headers[key.lower()] = value.strip()
            result = json.loads(await reader.readexactly(int(response_headers["content-length"])))
            assert result["history"][-1]["content"] == "ok"
            assert result["gate_decision"]["should_speculate"] is False
            assert result["telemetry"]["elapsed_seconds"] == 0.01
            assert result["telemetry"]["predictor_observation_present"] is True
            assert "private/repository" not in json.dumps(result)
            writer.close()
            await writer.wait_closed()
        finally:
            await app.close()

    asyncio.run(run())


def test_gateway_sanitizes_engine_errors():
    async def run():
        engine = FakeEngine()

        async def explode(_history, _executor):
            raise RuntimeError("/home/private/repository secret details")

        engine.execute_step_adaptive = explode
        app = await SpecAgentHTTPServer(engine, object(), bearer_token="secret").start()
        port = app.sockets[0].getsockname()[1]
        try:
            payload = json.dumps({"history": [], "mode": "adaptive"}).encode()
            status, body = await request(port, wire("POST", "/v1/step", payload))
            assert status == 500
            assert body == {"error": "internal server error"}
        finally:
            await app.close()

    asyncio.run(run())
