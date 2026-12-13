from __future__ import annotations

import asyncio
import json

from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.models.backend_control import HttpBackendLifecycleHook
from spec_agent.models.local_vllm import OpenAICompatibleTarget


class LocalSSEStream:
    """Tiny HTTP/1.1 close-delimited SSE client used only by this integration test."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, on_content=None) -> None:
        self.reader = reader
        self.writer = writer
        self.on_content = on_content
        self.closed = False

    @classmethod
    async def connect(cls, port: int, request: dict, on_content=None) -> "LocalSSEStream":
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        body = json.dumps(request).encode()
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        status = await reader.readline()
        assert b"200" in status
        while await reader.readline() not in (b"\r\n", b"\n", b""):
            pass
        return cls(reader, writer, on_content)

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        data_lines: list[str] = []
        while True:
            line = await self.reader.readline()
            if not line:
                if data_lines:
                    yield {"choices": [{"delta": json.loads("\n".join(data_lines))}]}
                return
            if line in (b"\r\n", b"\n"):
                if not data_lines:
                    continue
                data = "\n".join(data_lines)
                data_lines.clear()
                if data == "[DONE]":
                    return
                event = json.loads(data)
                if self.on_content is not None:
                    choices = event.get("choices", []) if isinstance(event, dict) else []
                    if any(choice.get("delta", {}).get("content") for choice in choices):
                        self.on_content()
                yield event
                continue
            if line.startswith(b"data:"):
                data_lines.append(line[5:].decode().strip())

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.writer.close()
        try:
            await self.writer.wait_closed()
        except ConnectionError:
            pass


class LocalCompletions:
    def __init__(self, port: int, candidate_chunk_received: asyncio.Event) -> None:
        self.port = port
        self.candidate_chunk_received = candidate_chunk_received

    async def create(self, **request):
        assert request["stream"] is True
        return await LocalSSEStream.connect(
            self.port, request, on_content=self.candidate_chunk_received.set
        )


def test_preemptive_miss_closes_real_loopback_sse_stream():
    async def run() -> None:
        candidate_chunk_received = asyncio.Event()
        disconnect_seen = asyncio.Event()
        requests: list[dict] = []
        control_calls: list[tuple[str, dict]] = []

        async def send_event(writer: asyncio.StreamWriter, event: object) -> None:
            payload = "[DONE]" if event == "[DONE]" else json.dumps(event)
            writer.write(b"data: " + payload.encode() + b"\n\n")
            await writer.drain()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                request_line = await reader.readline()
                assert request_line.startswith(b"POST ")
                request_path = request_line.decode().split()[1]
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    key, value = line.decode().split(":", 1)
                    headers[key.lower()] = value.strip()
                body = await reader.readexactly(int(headers["content-length"]))
                request = json.loads(body)
                if request_path.startswith("/control/"):
                    control_calls.append((request_path, request))
                    response = {"snapshot_id": "snapshot-1"} if request_path == "/control/snapshot" else {}
                    response_body = json.dumps(response).encode()
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                        + f"Content-Length: {len(response_body)}\r\nConnection: close\r\n\r\n".encode()
                        + response_body
                    )
                    await writer.drain()
                    return
                requests.append(request)
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()

                if request["tool_choice"] == "required":
                    await send_event(writer, {
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [{
                                "index": 0,
                                "function": {
                                    "name": "agent_tool",
                                    "arguments": '{"name":"inspect",',
                                },
                            }]},
                            "finish_reason": None,
                        }],
                    })
                    await send_event(writer, {
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [{
                                "index": 0,
                                "function": {"arguments": '"arguments":{}}'},
                            }]},
                            "finish_reason": None,
                        }],
                    })
                    await send_event(writer, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
                    await send_event(writer, {
                        "choices": [],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
                    })
                    await send_event(writer, "[DONE]")
                else:
                    messages = request["messages"]
                    tool_output = messages[-1]["content"]
                    if tool_output == "prediction":
                        await send_event(writer, {
                            "id": "candidate-request",
                            "choices": [{"index": 0, "delta": {"content": "candidate"}, "finish_reason": None}]
                        })
                        # The test succeeds only if closing the client stream
                        # reaches the local server while this response is open.
                        try:
                            await asyncio.wait_for(reader.read(1), timeout=3)
                            disconnect_seen.set()
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await send_event(writer, {
                            "choices": [{"index": 0, "delta": {"content": "corrected"}, "finish_reason": None}]
                        })
                        await send_event(writer, {"choices": [{"delta": {}, "finish_reason": "stop"}]})
                        await send_event(writer, {
                            "choices": [],
                            "usage": {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 21},
                        })
                        await send_event(writer, "[DONE]")
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        client = type("Client", (), {})()
        client.chat = type("Chat", (), {})()
        client.chat.completions = LocalCompletions(port, candidate_chunk_received)
        lifecycle = HttpBackendLifecycleHook(f"http://127.0.0.1:{port}")
        target = OpenAICompatibleTarget(
            client,
            "loopback-test",
            streaming=True,
            include_stream_usage=True,
            backend_lifecycle_hook=lifecycle,
        )

        async def world(_call, _history):
            return "prediction"

        observed_tool_names: list[str] = []

        async def real_tool(call):
            observed_tool_names.append(call.name)
            await candidate_chunk_received.wait()
            return "actual"

        engine = SpeculativeAgentEngine(target, world)
        try:
            snapshot_id = await lifecycle.on_fork_snapshot()
            history, _elapsed, verified = await asyncio.wait_for(
                engine.execute_step_speculative([], real_tool), timeout=5
            )
            await lifecycle.on_rollback_restore(snapshot_id)
            assert not verified
            assert disconnect_seen.is_set()
            assert history[-1]["content"] == "corrected"
            assert observed_tool_names == ["inspect"]
            cancelled = [row for row in target.usage_records if row.get("cancelled")]
            assert len(cancelled) == 1
            assert cancelled[0]["chunks_with_output"] == 1
            assert cancelled[0]["emitted_chunks_before_cancel"] == 1
            assert cancelled[0]["stream_close_completed"] is True
            assert cancelled[0]["request_id"] == "candidate-request"
            assert cancelled[0]["control_plane_abort_requested"] is True
            assert cancelled[0]["ttft_ms"] is not None
            assert "completion_tokens" not in cancelled[0]
            completed = [row for row in target.usage_records if not row.get("cancelled")]
            assert completed[0]["completion_tokens"] == 4
            assert completed[-1]["completion_tokens"] == 3
            assert len(requests) == 3  # initial tool call, cancelled candidate, correction
            assert control_calls == [
                ("/control/snapshot", {"action": "save"}),
                ("/control/abort", {"request_id": "candidate-request"}),
                ("/control/restore", {"snapshot_id": "snapshot-1"}),
            ]
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())
