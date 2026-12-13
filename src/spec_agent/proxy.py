"""Bounded pass-through proxy for OpenAI Chat Completions over HTTP/1.1.

This module deliberately does not speculate or execute tools. It forwards one
protocol endpoint to an explicitly configured upstream and preserves response
body bytes (including SSE/chunked framing) while streaming with backpressure.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import ssl
from http import HTTPStatus
from urllib.parse import urlsplit
from typing import Any

_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_CHUNK_SIZE = re.compile(rb"^[0-9A-Fa-f]+$")


def _is_loopback_host(value: str) -> bool:
    if value.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "upgrade",
}


class OpenAIChatCompletionsProxy:
    """Loopback-first pass-through for ``POST .../chat/completions``.

    ``upstream_base_url`` is an origin plus optional API prefix, e.g.
    ``https://api.openai.com/v1``. Incoming requests may use either
    ``/v1/chat/completions`` (normal Base URL usage) or
    ``/chat/completions``; the configured upstream prefix is retained.
    Redirects with a ``Location`` are rejected so the client cannot accidentally
    resend credentials to another origin. Request bodies are buffered only up to the configured cap;
    response bodies stream through in bounded chunks.
    """

    def __init__(
        self,
        upstream_base_url: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_request_bytes: int = 16 * 1024 * 1024,
        max_header_bytes: int = 32 * 1024,
        header_timeout_seconds: float = 15.0,
        idle_timeout_seconds: float = 90.0,
        max_concurrent_requests: int = 32,
    ) -> None:
        parsed = urlsplit(upstream_base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("upstream_base_url must be an http(s) origin and optional path prefix")
        if parsed.path and ("?" in parsed.path or "#" in parsed.path):
            raise ValueError("invalid upstream path prefix")
        try:
            upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("invalid upstream port") from exc
        if not 1 <= upstream_port <= 65535:
            raise ValueError("upstream port must be between 1 and 65535")
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be an integer between 0 and 65535")
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be a positive integer")
        if type(max_header_bytes) is not int or max_header_bytes < 1024:
            raise ValueError("max_header_bytes must be at least 1024")
        if type(max_concurrent_requests) is not int or max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be a positive integer")
        if not 0 < header_timeout_seconds < float("inf"):
            raise ValueError("header_timeout_seconds must be finite and positive")
        if not 0 < idle_timeout_seconds < float("inf"):
            raise ValueError("idle_timeout_seconds must be finite and positive")
        if not host or "\r" in host or "\n" in host or not _is_loopback_host(host):
            raise ValueError("proxy host must be a loopback address")
        if parsed.scheme == "http" and not _is_loopback_host(parsed.hostname):
            raise ValueError("non-loopback upstream URLs must use HTTPS")

        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.upstream_scheme = parsed.scheme
        self.upstream_hostname = parsed.hostname
        self.upstream_port = upstream_port
        self.upstream_host_header = parsed.netloc
        self.upstream_prefix = parsed.path.rstrip("/")
        self.host = host
        self.port = port
        self.max_request_bytes = max_request_bytes
        self.max_header_bytes = max_header_bytes
        self.header_timeout_seconds = float(header_timeout_seconds)
        self.idle_timeout_seconds = float(idle_timeout_seconds)
        self.max_concurrent_requests = max_concurrent_requests
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._server: asyncio.AbstractServer | None = None
        self._tls_context = ssl.create_default_context() if parsed.scheme == "https" else None

    @property
    def sockets(self):
        return self._server.sockets if self._server is not None else ()

    @property
    def bound_port(self) -> int:
        if not self.sockets:
            raise RuntimeError("proxy is not running")
        return int(self.sockets[0].getsockname()[1])

    async def start(self) -> "OpenAIChatCompletionsProxy":
        if self._server is not None:
            raise RuntimeError("proxy is already running")
        self._server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
            limit=max(8192, self.max_header_bytes + 1),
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
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        acquired = False
        response_started = False
        try:
            request_line, headers = await self._read_head(client_reader)
            method, target, version = self._parse_request_line(request_line)
            if version not in {"HTTP/1.0", "HTTP/1.1"}:
                await self._reply(client_writer, 505, {"error": "HTTP version not supported"})
                return
            if method != "POST":
                await self._reply(client_writer, 405, {"error": "method not allowed"})
                return
            upstream_path = self._upstream_request_path(target)
            if upstream_path is None:
                await self._reply(client_writer, 404, {"error": "unsupported endpoint"})
                return
            if self._semaphore.locked():
                await self._reply(client_writer, 429, {"error": "proxy capacity exhausted"})
                return
            auth_headers = [name for name, _ in headers if name.lower() == "authorization"]
            if len(auth_headers) > 1:
                raise ValueError("duplicate authorization header")
            body_length = self._content_length(headers)
            if body_length > self.max_request_bytes:
                await self._reply(client_writer, 413, {"error": "payload too large"})
                return
            if "expect" in headers:
                await self._reply(client_writer, 417, {"error": "expectation unsupported"})
                return

            await self._semaphore.acquire()
            acquired = True
            body = await asyncio.wait_for(
                client_reader.readexactly(body_length), timeout=self.header_timeout_seconds
            ) if body_length else b""
            upstream_reader, upstream_writer = await asyncio.wait_for(
                asyncio.open_connection(
                    self.upstream_hostname,
                    self.upstream_port,
                    ssl=self._tls_context,
                    server_hostname=self.upstream_hostname if self._tls_context else None,
                    limit=max(8192, self.max_header_bytes + 1),
                ),
                timeout=self.header_timeout_seconds,
            )
            self._write_upstream_request(upstream_writer, upstream_path, headers, body)
            await asyncio.wait_for(upstream_writer.drain(), timeout=self.header_timeout_seconds)

            status_line, response_headers = await self._read_head(upstream_reader)
            status, reason = self._parse_response_line(status_line)
            if 100 <= status < 200:
                await self._reply(client_writer, 502, {"error": "unsupported upstream response"})
                return
            self._validate_response_framing(response_headers)
            if status in {301, 302, 303, 307, 308} and any(
                name.lower() == "location" for name, _ in response_headers
            ):
                await self._reply(client_writer, 502, {"error": "upstream redirects unsupported"})
                return
            self._write_downstream_response(client_writer, status, reason, response_headers)
            response_started = True
            await client_writer.drain()
            await self._relay_response_body(
                upstream_reader, client_writer, status, response_headers
            )
        except asyncio.IncompleteReadError:
            if not response_started:
                await self._reply(client_writer, 400, {"error": "incomplete request"})
        except asyncio.TimeoutError:
            if not response_started:
                await self._reply(client_writer, 504, {"error": "upstream or request timeout"})
        except (ConnectionError, BrokenPipeError):
            pass
        except ValueError:
            if not response_started:
                await self._reply(client_writer, 400, {"error": "bad request"})
        except Exception:
            if not response_started:
                await self._reply(client_writer, 502, {"error": "upstream unavailable"})
        finally:
            if acquired:
                self._semaphore.release()
            if upstream_writer is not None:
                upstream_writer.close()
                try:
                    await upstream_writer.wait_closed()
                except (ConnectionError, BrokenPipeError, ssl.SSLError):
                    pass
            client_writer.close()
            try:
                await client_writer.wait_closed()
            except (ConnectionError, BrokenPipeError):
                pass

    async def _read_head(
        self, reader: asyncio.StreamReader
    ) -> tuple[bytes, list[tuple[str, str]]]:
        deadline = asyncio.get_running_loop().time() + self.header_timeout_seconds

        async def read_line() -> bytes:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            return await asyncio.wait_for(reader.readline(), timeout=remaining)

        line = await read_line()
        if not line.endswith(b"\n") or len(line) > 8192:
            raise ValueError("invalid start line")
        headers: list[tuple[str, str]] = []
        total = len(line)
        while True:
            raw = await read_line()
            total += len(raw)
            if total > self.max_header_bytes or not raw.endswith(b"\n"):
                raise ValueError("headers too large or incomplete")
            if raw in (b"\r\n", b"\n"):
                return line, headers
            try:
                name, value = raw.rstrip(b"\r\n").decode("latin-1").split(":", 1)
            except ValueError as exc:
                raise ValueError("malformed header") from exc
            name = name.strip()
            value = value.strip(" \t")
            if not _HEADER_NAME.fullmatch(name):
                raise ValueError("invalid header name")
            if any(ord(char) < 32 and char != "\t" or ord(char) == 127 for char in value):
                raise ValueError("invalid header value")
            headers.append((name, value))

    @staticmethod
    def _parse_request_line(line: bytes) -> tuple[str, str, str]:
        try:
            pieces = line.rstrip(b"\r\n").decode("ascii").split(" ")
        except UnicodeDecodeError as exc:
            raise ValueError("non-ASCII request line") from exc
        if len(pieces) != 3 or any(not piece for piece in pieces):
            raise ValueError("malformed request line")
        method, target, version = pieces
        return method.upper(), target, version

    @staticmethod
    def _content_length(headers: list[tuple[str, str]]) -> int:
        values = [value for name, value in headers if name.lower() == "content-length"]
        if any(name.lower() == "transfer-encoding" for name, _ in headers):
            raise ValueError("transfer encoding unsupported")
        if len(values) > 1:
            raise ValueError("duplicate content length")
        if not values:
            return 0
        value = values[0]
        if not value.isascii() or not value.isdecimal() or len(value) > 20:
            raise ValueError("invalid content length")
        return int(value)

    def _upstream_request_path(self, target: str) -> str | None:
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or parsed.fragment or not parsed.path.startswith("/"):
            return None
        if parsed.path not in {"/chat/completions", "/v1/chat/completions"}:
            return None
        path = f"{self.upstream_prefix}/chat/completions" or "/chat/completions"
        return f"{path}?{parsed.query}" if parsed.query else path

    def _write_upstream_request(
        self,
        writer: asyncio.StreamWriter,
        path: str,
        headers: list[tuple[str, str]],
        body: bytes,
    ) -> None:
        connection_tokens = {
            token.strip().lower()
            for name, value in headers if name.lower() == "connection"
            for token in value.split(",") if token.strip()
        }
        lines = [f"POST {path} HTTP/1.1\r\n"]
        for name, value in headers:
            lower = name.lower()
            if lower in _HOP_BY_HOP or lower in connection_tokens or lower in {
                "host", "content-length", "transfer-encoding", "expect", "trailer"
            }:
                continue
            lines.append(f"{name}: {value}\r\n")
        lines.append(f"Host: {self.upstream_host_header}\r\n")
        lines.append(f"Content-Length: {len(body)}\r\n")
        lines.append("Connection: close\r\n\r\n")
        writer.write("".join(lines).encode("latin-1") + body)

    @staticmethod
    def _parse_response_line(line: bytes) -> tuple[int, str]:
        try:
            parts = line.rstrip(b"\r\n").decode("latin-1").split(" ", 2)
            if len(parts) < 2 or parts[0] not in {"HTTP/1.0", "HTTP/1.1"}:
                raise ValueError("malformed upstream status line")
            status = int(parts[1])
            if not 100 <= status <= 599:
                raise ValueError("invalid upstream status")
            reason = parts[2] if len(parts) == 3 else HTTPStatus(status).phrase
            if any(ord(char) < 32 and char != "\t" or ord(char) == 127 for char in reason):
                raise ValueError("invalid upstream reason phrase")
            return status, reason
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("malformed upstream response") from exc

    @staticmethod
    def _write_downstream_response(
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        headers: list[tuple[str, str]],
    ) -> None:
        connection_tokens = {
            token.strip().lower()
            for name, value in headers if name.lower() == "connection"
            for token in value.split(",") if token.strip()
        }
        lines = [f"HTTP/1.1 {status} {reason}\r\n"]
        for name, value in headers:
            lower = name.lower()
            if lower in _HOP_BY_HOP or lower in connection_tokens:
                continue
            lines.append(f"{name}: {value}\r\n")
        lines.append("Connection: close\r\n\r\n")
        writer.write("".join(lines).encode("latin-1"))

    @staticmethod
    def _validate_response_framing(headers: list[tuple[str, str]]) -> None:
        encodings = [value for name, value in headers if name.lower() == "transfer-encoding"]
        lengths = [value for name, value in headers if name.lower() == "content-length"]
        if encodings and lengths:
            raise ValueError("upstream sent conflicting message framing")
        if len(lengths) > 1:
            raise ValueError("duplicate upstream content length")
        if lengths and (not lengths[0].isascii() or not lengths[0].isdecimal()):
            raise ValueError("invalid upstream content length")
        if encodings:
            tokens = [token.strip().lower() for value in encodings for token in value.split(",")]
            if not tokens or tokens[-1] != "chunked":
                raise ValueError("unsupported upstream transfer encoding")

    async def _relay_response_body(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        status: int,
        headers: list[tuple[str, str]],
    ) -> None:
        if status in {204, 304}:
            return
        transfer_encodings = [
            token.strip().lower()
            for name, value in headers if name.lower() == "transfer-encoding"
            for token in value.split(",") if token.strip()
        ]
        lengths = [value for name, value in headers if name.lower() == "content-length"]
        if len(lengths) > 1:
            raise ValueError("duplicate upstream content length")
        if transfer_encodings:
            if transfer_encodings[-1] != "chunked":
                raise ValueError("unsupported upstream transfer encoding")
            await self._relay_chunked(upstream_reader, client_writer)
            return
        elif lengths:
            if not lengths[0].isascii() or not lengths[0].isdecimal():
                raise ValueError("invalid upstream content length")
            remaining = int(lengths[0])
        else:
            remaining = None

        while remaining is None or remaining > 0:
            size = 64 * 1024 if remaining is None else min(64 * 1024, remaining)
            chunk = await asyncio.wait_for(
                upstream_reader.read(size), timeout=self.idle_timeout_seconds
            )
            if not chunk:
                if remaining is not None and remaining > 0:
                    raise asyncio.IncompleteReadError(b"", remaining)
                break
            if remaining is not None:
                remaining -= len(chunk)
            client_writer.write(chunk)
            await asyncio.wait_for(client_writer.drain(), timeout=self.idle_timeout_seconds)

    async def _relay_chunked(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        trailer_bytes = 0
        while True:
            line = await asyncio.wait_for(
                upstream_reader.readline(), timeout=self.idle_timeout_seconds
            )
            if len(line) > 8192 or not line.endswith(b"\r\n"):
                raise ValueError("malformed chunk size")
            try:
                size_text = line[:-2].split(b";", 1)[0]
                if not _CHUNK_SIZE.fullmatch(size_text):
                    raise ValueError("invalid chunk size")
                size = int(size_text, 16)
            except ValueError as exc:
                raise ValueError("invalid chunk size") from exc
            if size < 0:
                raise ValueError("invalid chunk size")
            client_writer.write(line)
            if size == 0:
                while True:
                    trailer = await asyncio.wait_for(
                        upstream_reader.readline(), timeout=self.idle_timeout_seconds
                    )
                    trailer_bytes += len(trailer)
                    if trailer_bytes > self.max_header_bytes or not trailer.endswith(b"\r\n"):
                        raise ValueError("malformed chunk trailers")
                    client_writer.write(trailer)
                    if trailer == b"\r\n":
                        await asyncio.wait_for(
                            client_writer.drain(), timeout=self.idle_timeout_seconds
                        )
                        return
            else:
                remaining = size
                while remaining:
                    piece = await asyncio.wait_for(
                        upstream_reader.readexactly(min(remaining, 64 * 1024)),
                        timeout=self.idle_timeout_seconds,
                    )
                    remaining -= len(piece)
                    client_writer.write(piece)
                    await asyncio.wait_for(
                        client_writer.drain(), timeout=self.idle_timeout_seconds
                    )
                terminator = await asyncio.wait_for(
                    upstream_reader.readexactly(2), timeout=self.idle_timeout_seconds
                )
                if terminator != b"\r\n":
                    raise ValueError("malformed chunk terminator")
                client_writer.write(terminator)
            await asyncio.wait_for(client_writer.drain(), timeout=self.idle_timeout_seconds)

    @staticmethod
    async def _reply(
        writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]
    ) -> None:
        phrase = HTTPStatus(status).phrase
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        response = (
            f"HTTP/1.1 {status} {phrase}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\nCache-Control: no-store\r\n\r\n"
        ).encode("ascii") + body
        writer.write(response)
        await writer.drain()
