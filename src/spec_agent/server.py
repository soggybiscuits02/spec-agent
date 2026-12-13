"""Small authenticated stdlib HTTP gateway for local agent processes."""

from __future__ import annotations

import asyncio
import hmac
import json
from dataclasses import asdict
from urllib.parse import urlsplit
from typing import Any

from spec_agent.core.engine import SpeculativeAgentEngine, ToolExecutor


class SpecAgentHTTPServer:
    """Expose health, budget, and single-step execution over authenticated HTTP.

    Binds to ``127.0.0.1`` by default. The service is intentionally minimal:
    use a trusted loopback boundary, keep the bearer token private, and place a
    reviewed TLS/auth proxy in front of it before any non-local deployment.
    Error responses contain no exception text or repository output.
    """

    def __init__(
        self,
        engine: SpeculativeAgentEngine,
        tool_executor: ToolExecutor,
        *,
        bearer_token: str,
        host: str = "127.0.0.1",
        port: int = 0,
        max_request_bytes: int = 64 * 1024,
        max_concurrent_steps: int = 4,
        request_timeout_seconds: float = 10.0,
        max_history_messages: int = 2048,
    ) -> None:
        if (
            not bearer_token
            or "\r" in bearer_token
            or "\n" in bearer_token
            or not bearer_token.isascii()
        ):
            raise ValueError("bearer_token must be non-empty ASCII without newlines")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be an integer between 0 and 65535")
        limits = (max_request_bytes, max_concurrent_steps, max_history_messages)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("gateway limits must be positive integers")
        if not isinstance(request_timeout_seconds, (int, float)) or not (
            0 < request_timeout_seconds < float("inf")
        ):
            raise ValueError("request_timeout_seconds must be finite and positive")
        if not host or "\r" in host or "\n" in host:
            raise ValueError("host must be non-empty and contain no newlines")
        self.engine = engine
        self.tool_executor = tool_executor
        self.bearer_token = bearer_token
        self.host = host
        self.port = port
        self.max_request_bytes = max_request_bytes
        self.max_concurrent_steps = max_concurrent_steps
        self.request_timeout_seconds = request_timeout_seconds
        self.max_history_messages = max_history_messages
        self._semaphore = asyncio.Semaphore(max_concurrent_steps)
        self._server: asyncio.AbstractServer | None = None

    @property
    def sockets(self):
        return self._server.sockets if self._server is not None else ()

    async def start(self) -> "SpecAgentHTTPServer":
        if self._server is not None:
            raise RuntimeError("gateway is already running")
        self._server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
            limit=max(self.max_request_bytes + 1, 8192),
        )
        return self

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        acquired = False
        try:
            request_line = await asyncio.wait_for(
                reader.readline(), timeout=self.request_timeout_seconds
            )
            if len(request_line) > 8192 or not request_line.endswith(b"\n"):
                await self._respond(writer, 400, {"error": "bad request"})
                return
            try:
                method, raw_path, version = request_line.decode("ascii").strip().split(" ")
            except (UnicodeDecodeError, ValueError):
                await self._respond(writer, 400, {"error": "bad request"})
                return
            if version not in {"HTTP/1.0", "HTTP/1.1"}:
                await self._respond(writer, 505, {"error": "http version not supported"})
                return
            headers: dict[str, str] = {}
            header_bytes = 0
            while True:
                line = await asyncio.wait_for(
                    reader.readline(), timeout=self.request_timeout_seconds
                )
                header_bytes += len(line)
                if header_bytes > 16 * 1024 or not line.endswith(b"\n"):
                    await self._respond(writer, 431, {"error": "headers too large"})
                    return
                if line in (b"\r\n", b"\n"):
                    break
                try:
                    name, value = line.decode("ascii").split(":", 1)
                except (UnicodeDecodeError, ValueError):
                    await self._respond(writer, 400, {"error": "bad request"})
                    return
                key = name.strip().lower()
                if not key or key in headers:
                    await self._respond(writer, 400, {"error": "bad request"})
                    return
                headers[key] = value.strip()

            auth = headers.get("authorization", "")
            prefix = "Bearer "
            supplied = auth[len(prefix):] if auth.startswith(prefix) else ""
            if not hmac.compare_digest(supplied, self.bearer_token):
                await self._respond(
                    writer, 401, {"error": "unauthorized"}, extra_headers={"WWW-Authenticate": "Bearer"}
                )
                return
            if headers.get("transfer-encoding") is not None:
                await self._respond(writer, 400, {"error": "transfer encoding unsupported"})
                return
            if headers.get("expect") is not None:
                await self._respond(writer, 417, {"error": "expectation unsupported"})
                return
            raw_length = headers.get("content-length", "0")
            if not raw_length.isascii() or not raw_length.isdecimal():
                await self._respond(writer, 400, {"error": "invalid content length"})
                return
            if len(raw_length) > 20:
                await self._respond(writer, 413, {"error": "payload too large"})
                return
            body_length = int(raw_length)
            if body_length > self.max_request_bytes:
                await self._respond(writer, 413, {"error": "payload too large"})
                return

            path = urlsplit(raw_path)
            if path.scheme or path.netloc or not raw_path.startswith("/"):
                await self._respond(writer, 400, {"error": "invalid request target"})
                return
            if path.query or path.fragment:
                await self._respond(writer, 400, {"error": "invalid request target"})
                return
            if method == "GET" and path.path == "/v1/health":
                await self._respond(writer, 200, {"status": "ok"})
                return
            if method == "GET" and path.path == "/v1/budget":
                controller = getattr(self.engine, "episode_budget_controller", None)
                await self._respond(
                    writer, 200,
                    {"budget": controller.metrics() if controller is not None else None},
                )
                return
            if path.path != "/v1/step":
                await self._respond(writer, 404, {"error": "not found"})
                return
            if method != "POST":
                await self._respond(writer, 405, {"error": "method not allowed"})
                return
            if self._semaphore.locked():
                await self._respond(writer, 429, {"error": "step capacity exhausted"})
                return
            await self._semaphore.acquire()
            acquired = True
            body = await asyncio.wait_for(
                reader.readexactly(body_length), timeout=self.request_timeout_seconds
            ) if body_length else b"{}"
            try:
                payload = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                await self._respond(writer, 400, {"error": "invalid JSON"})
                return
            if not isinstance(payload, dict):
                await self._respond(writer, 400, {"error": "request must be a JSON object"})
                return
            history = payload.get("history")
            mode = payload.get("mode", "adaptive")
            if (
                not isinstance(history, list)
                or len(history) > self.max_history_messages
                or any(not isinstance(message, dict) for message in history)
            ):
                await self._respond(writer, 400, {"error": "invalid history"})
                return
            if mode == "adaptive":
                updated, elapsed, verified, decision = await self.engine.execute_step_adaptive(
                    history, self.tool_executor
                )
                decision_payload = asdict(decision)
            elif mode == "speculative":
                updated, elapsed, verified = await self.engine.execute_step_speculative(
                    history, self.tool_executor
                )
                decision_payload = None
            elif mode == "sequential":
                updated, elapsed = await self.engine.execute_step_sequential(
                    history, self.tool_executor
                )
                verified = None
                decision_payload = None
            else:
                await self._respond(writer, 400, {"error": "unknown execution mode"})
                return
            result = {
                "history": updated,
                "elapsed_seconds": elapsed,
                "verified": verified,
                "gate_decision": decision_payload,
                "telemetry": self._safe_telemetry(self.engine.last_step_metrics),
            }
            controller = getattr(self.engine, "episode_budget_controller", None)
            if controller is not None:
                result["budget"] = controller.metrics()
            try:
                json.dumps(result, allow_nan=False)
            except (TypeError, ValueError):
                await self._respond(writer, 500, {"error": "execution result unavailable"})
                return
            await self._respond(writer, 200, result)
        except asyncio.IncompleteReadError:
            await self._respond(writer, 400, {"error": "incomplete request"})
        except asyncio.TimeoutError:
            await self._respond(writer, 408, {"error": "request timeout"})
        except (ConnectionError, BrokenPipeError):
            pass
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._respond(writer, 500, {"error": "internal server error"})
        finally:
            if acquired:
                self._semaphore.release()
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, BrokenPipeError):
                pass

    @staticmethod
    def _safe_telemetry(metrics: Any) -> dict[str, Any]:
        """Keep engine diagnostics structured without forwarding exception text."""
        if not isinstance(metrics, dict):
            return {}
        safe: dict[str, Any] = {}
        for key, value in metrics.items():
            if key in {"branch_selection_error", "predictor_observation_error"}:
                safe[f"{key.removesuffix('_error')}_present"] = value is not None
            else:
                safe[key] = value
        return safe

    @staticmethod
    async def _respond(
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        reason = {
            200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 408: "Request Timeout", 413: "Payload Too Large",
            417: "Expectation Failed", 429: "Too Many Requests", 431: "Request Header Fields Too Large",
            500: "Internal Server Error", 505: "HTTP Version Not Supported",
        }.get(status, "Error")
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
            "Connection": "close",
            "Cache-Control": "no-store",
            **(extra_headers or {}),
        }
        head = f"HTTP/1.1 {status} {reason}\r\n" + "".join(
            f"{name}: {value}\r\n" for name, value in headers.items()
        ) + "\r\n"
        writer.write(head.encode("ascii") + body)
        await writer.drain()
