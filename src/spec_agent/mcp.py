"""Transparent, bounded MCP stdio relay with optional workspace-bound learning."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from concurrent.futures import CancelledError
from collections import OrderedDict
from pathlib import Path
from typing import Any

from spec_agent.core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint
from spec_agent.proxy_turn import ContextualToolCall, strict_json_loads
from spec_agent.tools.canonicalize import canonicalize_pytest_output
from spec_agent.workspace_state import workspace_bayesian_state_path

_DEFAULT_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_DEFAULT_MAX_PENDING_CALLS = 2048
_PENDING_TTL_SECONDS = 15 * 60


def _rpc_id_key(value: Any) -> str | None:
    if isinstance(value, str) or (type(value) is int):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return None


def _compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _tool_result_text(response: dict[str, Any]) -> str | None:
    if "error" in response:
        return _compact_json({"jsonrpc_error": response["error"]})
    result = response.get("result")
    if not isinstance(result, dict):
        return None
    if result.get("isError") is True:
        return _compact_json({"isError": True, "content": result.get("content")})
    content = result.get("content")
    if (
        isinstance(content, list) and len(content) == 1
        and isinstance(content[0], dict) and content[0].get("type") == "text"
        and isinstance(content[0].get("text"), str)
    ):
        return content[0]["text"]
    if content is not None:
        return _compact_json({"content": content, "structuredContent": result.get("structuredContent")})
    return _compact_json(result)


def _write_stdout(data: bytes) -> None:
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


async def run_mcp_wrap(
    command: list[str],
    *,
    workspace_root: str | os.PathLike[str],
    state_file: str | os.PathLike[str] | None = None,
    max_message_bytes: int = _DEFAULT_MAX_MESSAGE_BYTES,
    max_pending_calls: int = _DEFAULT_MAX_PENDING_CALLS,
    summary: bool = False,
) -> int:
    """Relay newline-delimited JSON-RPC bytes and learn completed tools/call pairs.

    Only parsed `tools/call` request/response pairs are observed. All bytes are
    forwarded unchanged. Oversized or malformed messages still relay unchanged
    when within the configured line cap; they simply do not produce a learning
    record. State is private, opt-in by virtue of this explicit wrapper, and
    isolated by a caller-declared Git-visible workspace fingerprint.
    """
    if not command:
        raise ValueError("mcp-wrap requires a server command after --")
    if type(max_message_bytes) is not int or max_message_bytes < 1024:
        raise ValueError("max_message_bytes must be at least 1024")
    if type(max_pending_calls) is not int or max_pending_calls < 1:
        raise ValueError("max_pending_calls must be positive")
    root = Path(workspace_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("workspace must be an existing directory")
    workspace_fingerprint = GitWorkspaceFingerprint(root)
    resolved_state = workspace_bayesian_state_path(root, state_file)
    model = await asyncio.to_thread(
        BayesianOutcomeModel,
        lambda call: call.context_key,
        canonicalize=canonicalize_pytest_output,
        persistence_path=resolved_state,
        workspace_fingerprint=lambda: workspace_fingerprint.cached_fingerprint,
    )
    pending_calls: OrderedDict[str, tuple[str, dict[str, Any], float] | None] = OrderedDict()
    metrics = {"tools_observed": 0, "observation_errors": 0, "tool_latency_ms_total": 0.0}

    loop = asyncio.get_running_loop()
    client_reader: asyncio.StreamReader | None = None
    client_transport: asyncio.BaseTransport | None = None
    windows_input: asyncio.Queue[bytes] | None = None
    if os.name == "nt":
        # ProactorEventLoop does not provide reliable connect_read_pipe support
        # for the parent process's stdin. A daemon reader thread keeps the
        # relay async without blocking the loop or delaying interpreter exit.
        windows_input = asyncio.Queue(maxsize=1)

        def pump_stdin() -> None:
            while True:
                try:
                    line = sys.stdin.buffer.readline(max_message_bytes + 1)
                except (OSError, ValueError):
                    line = b""
                try:
                    asyncio.run_coroutine_threadsafe(windows_input.put(line), loop).result()
                except (CancelledError, RuntimeError):
                    return
                if not line:
                    return

        threading.Thread(target=pump_stdin, name="mcp-stdin-reader", daemon=True).start()
    else:
        client_reader = asyncio.StreamReader(limit=max_message_bytes + 1)
        client_protocol = asyncio.StreamReaderProtocol(client_reader)
        client_transport, _ = await loop.connect_read_pipe(lambda: client_protocol, sys.stdin.buffer)
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            limit=max_message_bytes + 1,
        )
    except BaseException:
        client_transport.close()
        raise
    assert process.stdin is not None and process.stdout is not None

    def expire_pending(now: float) -> None:
        expired = [key for key, value in pending_calls.items()
                   if value is not None and now - value[2] > _PENDING_TTL_SECONDS]
        for key in expired:
            pending_calls.pop(key, None)

    async def client_to_server() -> None:
        while True:
            try:
                if windows_input is not None:
                    line = await windows_input.get()
                else:
                    assert client_reader is not None
                    line = await client_reader.readline()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise ValueError("MCP client message exceeded max-message-bytes") from exc
            if not line:
                process.stdin.close()
                try:
                    await process.stdin.wait_closed()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if len(line) > max_message_bytes:
                raise ValueError("MCP client message exceeded max-message-bytes")
            now = time.perf_counter()
            expire_pending(now)
            try:
                message = strict_json_loads(line.rstrip(b"\r\n"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                message = None
            if isinstance(message, dict) and message.get("jsonrpc") == "2.0" and message.get("method") == "tools/call":
                call_id = _rpc_id_key(message.get("id"))
                params = message.get("params")
                if call_id is not None and isinstance(params, dict):
                    name = params.get("name")
                    arguments = params.get("arguments", {})
                    if isinstance(name, str) and name and isinstance(arguments, dict):
                        if call_id in pending_calls:
                            # Duplicate outstanding JSON-RPC IDs are ambiguous.
                            pending_calls[call_id] = None
                        else:
                            pending_calls[call_id] = (name, arguments, now)
                        pending_calls.move_to_end(call_id)
                        while len(pending_calls) > max_pending_calls:
                            pending_calls.popitem(last=False)
            process.stdin.write(line)
            await process.stdin.drain()

    async def server_to_client() -> None:
        while True:
            try:
                line = await process.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise ValueError("MCP server message exceeded max-message-bytes") from exc
            if not line:
                return
            if len(line) > max_message_bytes:
                raise ValueError("MCP server message exceeded max-message-bytes")
            now = time.perf_counter()
            expire_pending(now)
            try:
                message = strict_json_loads(line.rstrip(b"\r\n"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                message = None
            if isinstance(message, dict) and "id" in message:
                call_id = _rpc_id_key(message.get("id"))
                pending = pending_calls.pop(call_id, None) if call_id is not None else None
                if pending is not None:
                    name, arguments, started = pending
                    outcome = _tool_result_text(message)
                    if outcome is not None:
                        try:
                            digest = await workspace_fingerprint.aget_digest(None)
                            if digest is not None:
                                call = ContextualToolCall(name, arguments, f"workspace:{digest}")
                                await asyncio.to_thread(
                                    model.observe, call, canonicalize_pytest_output(outcome)
                                )
                                metrics["tools_observed"] += 1
                                metrics["tool_latency_ms_total"] += max(0.0, (now - started) * 1000)
                        except Exception:
                            metrics["observation_errors"] += 1
            _write_stdout(line)

    sender = asyncio.create_task(client_to_server(), name="mcp-client-to-server")
    receiver = asyncio.create_task(server_to_client(), name="mcp-server-to-client")
    try:
        done, _pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        if receiver in done:
            # A server that exits first cannot serve further client calls.
            if process.stdin and not process.stdin.is_closing():
                process.stdin.close()
            if not sender.done():
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)
        else:
            await receiver
        return await process.wait()
    except BaseException:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        raise
    finally:
        for task in (sender, receiver):
            if not task.done():
                task.cancel()
        await asyncio.gather(sender, receiver, return_exceptions=True)
        if client_transport is not None:
            client_transport.close()
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        if summary:
            count = int(metrics["tools_observed"])
            metrics["tool_latency_ms_mean"] = (
                float(metrics["tool_latency_ms_total"]) / count if count else None
            )
            metrics["state_file"] = str(resolved_state)
            print("spec-agent mcp summary: " + json.dumps(metrics, sort_keys=True), file=sys.stderr, flush=True)
