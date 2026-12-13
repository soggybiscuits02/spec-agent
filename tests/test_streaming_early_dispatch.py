from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.models.local_vllm import OpenAICompatibleTarget


class SocketSSEStream:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, port: int, request: dict[str, Any]) -> "SocketSSEStream":
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        body = json.dumps(request).encode()
        writer.write(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        status = await reader.readline()
        assert b"200" in status
        while await reader.readline() not in (b"\r\n", b"\n", b""):
            pass
        return cls(reader, writer)

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        data_lines: list[str] = []
        while True:
            line = await self.reader.readline()
            if not line:
                return
            if line in (b"\r\n", b"\n"):
                if not data_lines:
                    continue
                data = "\n".join(data_lines)
                data_lines.clear()
                if data == "[DONE]":
                    return
                yield json.loads(data)
            elif line.startswith(b"data:"):
                data_lines.append(line[5:].decode().strip())

    async def close(self) -> None:
        self.writer.close()
        try:
            await self.writer.wait_closed()
        except ConnectionError:
            pass


class SocketCompletions:
    def __init__(self, port: int) -> None:
        self.port = port

    async def create(self, **request):
        assert request["stream"] is True
        return await SocketSSEStream.connect(self.port, request)


class EarlySafeTool:
    early_dispatch_safe_tools = frozenset({"inspect"})

    def __init__(self, started: asyncio.Event, *, wait_forever: bool = False) -> None:
        self.started = started
        self.wait_forever = wait_forever
        self.cancelled = asyncio.Event()

    async def __call__(self, call):
        assert call.name == "inspect"
        self.started.set()
        try:
            if self.wait_forever:
                await asyncio.Event().wait()
            return "actual"
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class Predictor:
    def __init__(self, *, wait_forever: bool = False) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.wait_forever = wait_forever

    async def __call__(self, _call, _history):
        self.started.set()
        try:
            if self.wait_forever:
                await asyncio.Event().wait()
            else:
                await asyncio.sleep(0)
            return "actual"
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


def test_early_tool_and_prediction_start_before_done_and_final_call_is_verified():
    async def run() -> None:
        tool_started = asyncio.Event()
        candidate_started = asyncio.Event()
        timestamps: dict[str, float] = {}
        requests: list[dict[str, Any]] = []

        async def send(writer: asyncio.StreamWriter, payload: object) -> None:
            encoded = "[DONE]" if payload == "[DONE]" else json.dumps(payload)
            writer.write(b"data: " + encoded.encode() + b"\n\n")
            await writer.drain()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                request_line = await reader.readline()
                headers = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    key, value = line.decode().split(":", 1)
                    headers[key.lower()] = value.strip()
                request = json.loads(await reader.readexactly(int(headers["content-length"])))
                requests.append(request)
                if request["tool_choice"] == "none":
                    timestamps["candidate_started"] = time.perf_counter()
                    candidate_started.set()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                if request["tool_choice"] == "required":
                    await send(writer, {"choices": [{"delta": {"tool_calls": [{
                        "index": 0,
                        "function": {"name": "agent_tool", "arguments": '{"name":"inspect",'},
                    }]}, "finish_reason": None}]})
                    await send(writer, {"choices": [{"delta": {"tool_calls": [{
                        "index": 0,
                        "function": {"arguments": '"arguments":{}}'},
                    }]}, "finish_reason": None}]})
                    # The socket server waits for real tool launch before
                    # sending the finish/usage/[DONE] tail.
                    await asyncio.wait_for(tool_started.wait(), timeout=2)
                    timestamps["tool_started"] = time.perf_counter()
                    await asyncio.wait_for(candidate_started.wait(), timeout=2)
                    await send(writer, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
                    await send(writer, {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}})
                    await asyncio.sleep(0.08)
                    timestamps["done"] = time.perf_counter()
                    await send(writer, "[DONE]")
                else:
                    await send(writer, {"choices": [{"delta": {"content": "continued"}, "finish_reason": None}]})
                    await send(writer, {"choices": [{"delta": {}, "finish_reason": "stop"}]})
                    await send(writer, "[DONE]")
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
        client.chat.completions = SocketCompletions(port)
        target = OpenAICompatibleTarget(client, "loopback", streaming=True)
        predictor = Predictor()
        tool = EarlySafeTool(tool_started)
        engine = SpeculativeAgentEngine(target, predictor)
        try:
            history, _elapsed, verified = await asyncio.wait_for(
                engine.execute_step_speculative([], tool), timeout=4
            )
            assert verified is True
            assert history[-1]["content"] == "continued"
            assert predictor.started.is_set()
            assert timestamps["tool_started"] < timestamps["done"]
            assert timestamps["candidate_started"] < timestamps["done"]
            assert len(requests) == 2
            first_turn = next(row for row in target.usage_records if row["phase"] == "tool_call")
            assert first_turn["early_dispatch_started"] is True
            assert first_turn["early_dispatch_tool"] == "inspect"
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())


def test_corrupted_trailing_bytes_cancel_early_tool_and_predictor_without_continuation():
    async def run() -> None:
        tool_started = asyncio.Event()
        done_sent = asyncio.Event()
        predictor = Predictor(wait_forever=True)
        requests: list[dict[str, Any]] = []

        async def send(writer: asyncio.StreamWriter, payload: object) -> None:
            encoded = "[DONE]" if payload == "[DONE]" else json.dumps(payload)
            writer.write(b"data: " + encoded.encode() + b"\n\n")
            await writer.drain()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.readline()
                headers = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    key, value = line.decode().split(":", 1)
                    headers[key.lower()] = value.strip()
                request = json.loads(await reader.readexactly(int(headers["content-length"])))
                requests.append(request)
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                await send(writer, {"choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"name": "agent_tool", "arguments": '{"name":"inspect",'},
                }]}, "finish_reason": None}]})
                await send(writer, {"choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": '"arguments":{}}'},
                }]}, "finish_reason": None}]})
                await asyncio.wait_for(tool_started.wait(), timeout=2)
                await asyncio.wait_for(predictor.started.wait(), timeout=2)
                # A valid closed JSON object was already observed. Appending
                # non-whitespace makes the final accumulated payload invalid.
                await send(writer, {"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "function": {"arguments": "CORRUPT"},
                }]}, "finish_reason": None}]})
                await send(writer, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
                await send(writer, "[DONE]")
                done_sent.set()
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
        client.chat.completions = SocketCompletions(port)
        target = OpenAICompatibleTarget(client, "loopback", streaming=True)
        tool = EarlySafeTool(tool_started, wait_forever=True)
        engine = SpeculativeAgentEngine(target, predictor)
        try:
            with pytest.raises(ValueError, match="invalid streamed"):
                await asyncio.wait_for(engine.execute_step_speculative([], tool), timeout=4)
            assert done_sent.is_set()
            assert tool.cancelled.is_set()
            assert predictor.cancelled.is_set()
            assert len(requests) == 1  # no speculative/corrective continuation
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())
