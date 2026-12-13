from __future__ import annotations

import asyncio
import json
import sys

import pytest

from spec_agent.cli import main
from spec_agent.proxy import OpenAIChatCompletionsProxy


async def _read_http_response(port: int, request_bytes: bytes) -> tuple[bytes, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request_bytes)
    await writer.drain()
    head = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            break
        head.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    body = await reader.read()
    writer.close()
    await writer.wait_closed()
    return bytes(head), body


def _post(path: str, body: bytes, *, authorization: str = "Bearer upstream-secret") -> bytes:
    return (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode()
        + f"Authorization: {authorization}\r\nContent-Type: application/json\r\n".encode()
        + f"Content-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n".encode()
        + body
    )


def test_chat_completions_proxy_streams_chunked_sse_and_forwards_auth_to_configured_origin():
    async def run():
        observed: dict[str, object] = {}
        sse = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        chunked_body = (
            f"{len(sse):x}\r\n".encode() + sse + b"\r\n"
            + b"0\r\nX-Stream-End: yes\r\n\r\n"
        )

        async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                request_line = await reader.readline()
                headers = {}
                while True:
                    line = await reader.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    name, value = line.decode("latin-1").split(":", 1)
                    headers.setdefault(name.lower(), []).append(value.strip())
                payload = await reader.readexactly(int(headers["content-length"][0]))
                observed["request_line"] = request_line
                observed["headers"] = headers
                observed["payload"] = payload
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\nTrailer: X-Stream-End\r\nConnection: close\r\n\r\n"
                    + chunked_body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        upstream_server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        upstream_port = upstream_server.sockets[0].getsockname()[1]
        proxy = await OpenAIChatCompletionsProxy(
            f"http://127.0.0.1:{upstream_port}/v1", port=0,
        ).start()
        payload = json.dumps({"model": "test", "stream": True}).encode()
        try:
            head, body = await asyncio.wait_for(
                _read_http_response(proxy.bound_port, _post("/v1/chat/completions", payload)), 2
            )
            assert b"HTTP/1.1 200 OK" in head
            assert b"content-type: text/event-stream" in head.lower()
            assert b"Transfer-Encoding: chunked" in head
            assert b"Trailer: X-Stream-End" in head
            assert body == chunked_body
            assert observed["request_line"] == b"POST /v1/chat/completions HTTP/1.1\r\n"
            assert observed["headers"]["authorization"] == ["Bearer upstream-secret"]
            assert observed["headers"]["host"] == [f"127.0.0.1:{upstream_port}"]
            assert observed["headers"]["connection"] == ["close"]
            assert observed["payload"] == payload
        finally:
            await proxy.close()
            upstream_server.close()
            await upstream_server.wait_closed()

    asyncio.run(run())


def test_proxy_rejects_oversize_before_body_read_and_unknown_paths():
    async def run():
        proxy = await OpenAIChatCompletionsProxy(
            "http://127.0.0.1:1/v1", port=0, max_request_bytes=8,
        ).start()
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy.bound_port)
            writer.write(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Length: 9\r\n\r\n"
            )
            await writer.drain()
            status = await asyncio.wait_for(reader.readline(), 1)
            assert b"413" in status
            writer.close()
            await writer.wait_closed()

            head, body = await _read_http_response(
                proxy.bound_port, _post("/v1/embeddings", b"{}")
            )
            assert b"404" in head
            assert json.loads(body) == {"error": "unsupported endpoint"}
        finally:
            await proxy.close()

    asyncio.run(run())


def test_wrap_sets_only_requested_base_url_and_preserves_child_exit_code():
    child = (
        "import os,sys; "
        "assert os.environ['OPENAI_BASE_URL'].startswith('http://127.0.0.1:'); "
        "sys.exit(7)"
    )
    result = main([
        "wrap", "--upstream", "http://127.0.0.1:1/v1", "--",
        sys.executable, "-c", child,
    ])
    assert result == 7


def test_proxy_rejects_cross_origin_redirect_instead_of_forwarding_credentials():
    async def run():
        redirected = asyncio.Event()

        async def upstream(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            writer.write(
                b"HTTP/1.1 302 Found\r\nLocation: https://other.example/collect\r\n"
                b"Content-Length: 0\r\nConnection: close\r\n\r\n"
            )
            await writer.drain()
            redirected.set()
            writer.close()
            await writer.wait_closed()

        upstream_server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        upstream_port = upstream_server.sockets[0].getsockname()[1]
        proxy = await OpenAIChatCompletionsProxy(
            f"http://127.0.0.1:{upstream_port}/v1", port=0,
        ).start()
        try:
            head, body = await _read_http_response(
                proxy.bound_port, _post("/v1/chat/completions", b"{}")
            )
            assert b"502" in head
            assert b"Location:" not in head
            assert json.loads(body) == {"error": "upstream redirects unsupported"}
            assert redirected.is_set()
        finally:
            await proxy.close()
            upstream_server.close()
            await upstream_server.wait_closed()

    asyncio.run(run())


def test_proxy_requires_loopback_bind_and_tls_for_remote_upstreams():
    with pytest.raises(ValueError, match="loopback address"):
        OpenAIChatCompletionsProxy("http://127.0.0.1:8000/v1", host="0.0.0.0")
    with pytest.raises(ValueError, match="must use HTTPS"):
        OpenAIChatCompletionsProxy("http://api.example.test/v1")
