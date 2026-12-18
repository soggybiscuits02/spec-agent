"""Bounded HTTP/1.1 proxy with conservative OpenAI/Anthropic turn-ahead.

The proxy forwards configured Chat Completions, Anthropic Messages, or stateless
OpenAI Responses endpoints and preserves upstream response bytes while streaming
with backpressure. It never executes tools; it may learn tool outcomes and prefetch a
continuation, serving it only after exact request, prefix, ID, and output checks.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import re
import ssl
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from spec_agent.core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint
from spec_agent.core.budget import EpisodeBudgetController
from spec_agent.core.calibration import CalibrationAuditor
from spec_agent.core.controller import TurnSpeculationController
from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.models.lifecycle import BackendLifecycleHook
from spec_agent.proxy_buffer import InFlightSSEBuffer
from spec_agent.proxy_coordinator import (
    TurnAheadProxyCoordinator,
    _PendingToolTurn,
    _PrefetchCandidate,
)
from spec_agent.tools.canonicalize import (
    canonicalize_clean_pass_summary,
    canonicalize_pytest_output,
)
from spec_agent.proxy_formats import FORMATS_BY_PATH, WireFormatAdapter
from spec_agent.workspace_state import workspace_bayesian_state_path
from spec_agent.proxy_turn import strict_json_loads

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
_WORKSPACE_DIGEST_HEADER = "x-spec-agent-workspace-digest"


class OpenAIChatCompletionsProxy:
    """Loopback-first proxy for OpenAI Chat Completions and Anthropic Messages.

In addition to transparent pass-through, the proxy can learn strict,
single-function-tool turns and prefetch one likely continuation. It never
invokes the tool and serves a candidate only when the complete follow-up
request, preceding input prefix, ordered tool-call IDs, and every tool output match.
    Unsupported or mismatched cases use the real upstream request.

    ``upstream_base_url`` is an origin plus optional API prefix, e.g.
    ``https://api.openai.com/v1``. The accepted local paths are
    ``/v1/chat/completions``, ``/chat/completions``, ``/v1/messages``,
    ``/messages``, ``/v1/responses``, and ``/responses``; the configured upstream
    prefix is retained. Stateful Responses continuation requests are pass-through-only. Redirects with
    a ``Location`` are rejected. Request bodies and speculative SSE buffering
    have explicit size bounds; response bodies stream with backpressure.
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
        prefetch_ready_timeout_seconds: float = 0.25,
        max_concurrent_requests: int = 32,
        max_concurrent_prefetches: int = 8,
        max_prefetch_buffer_bytes: int = 2 * 1024 * 1024,
        max_speculative_branches: int = 1,
        max_speculative_completion_tokens: int = 512,
        max_pending_turns: int = 32,
        pending_ttl_seconds: float = 120.0,
        prefetch_ttl_ms: int = 10_000,
        max_session_rewrites: int = 512,
        parallel_safe_tools: set[str] | frozenset[str] | None = None,
        max_parallel_tools: int = 4,
        parallel_failure_delta: float = 0.05,
        max_prefetch_branches: int | None = None,
        prefetch_compute_weight_ms_per_unit: float = 0.0,
        output_canonicalizer: Callable[[str], str] = canonicalize_pytest_output,
        clean_pass_summary: bool = False,
        enable_counterfactual_synthesis: bool = False,
        counterfactual_transition_confidence: float | None = None,
        enable_session_rewrites: bool = True,
        workspace_root: str | None = None,
        bayesian_state_file: str | None = None,
        enabled_protocols: set[str] | frozenset[str] | None = None,
        adaptive_gate: AdaptiveSpeculationGate | None = None,
        bayesian_model: Any | None = None,
        calibration_auditor: CalibrationAuditor | None = None,
        episode_budget_controller: EpisodeBudgetController | None = None,
        backend_lifecycle_hook: BackendLifecycleHook | None = None,
        turn_controller: TurnSpeculationController | None = None,
    ) -> None:
        if max_prefetch_branches is not None:
            if type(max_prefetch_branches) is not int or not 1 <= max_prefetch_branches <= 16:
                raise ValueError("max_prefetch_branches must be between 1 and 16")
            if max_speculative_branches != 1 and max_speculative_branches != max_prefetch_branches:
                raise ValueError("max_speculative_branches and max_prefetch_branches disagree")
            max_speculative_branches = max_prefetch_branches
        if not math.isfinite(prefetch_compute_weight_ms_per_unit) or prefetch_compute_weight_ms_per_unit < 0:
            raise ValueError("prefetch_compute_weight_ms_per_unit must be finite and non-negative")
        if type(clean_pass_summary) is not bool or type(enable_counterfactual_synthesis) is not bool:
            raise TypeError("clean_pass_summary and enable_counterfactual_synthesis must be booleans")
        if clean_pass_summary:
            if output_canonicalizer is not canonicalize_pytest_output:
                raise ValueError("clean_pass_summary cannot be combined with a custom output_canonicalizer")
            output_canonicalizer = canonicalize_clean_pass_summary
        if enable_counterfactual_synthesis:
            if not clean_pass_summary:
                raise ValueError("counterfactual synthesis requires clean_pass_summary=True")
            if max_speculative_branches not in (1, 2):
                raise ValueError("counterfactual synthesis supports at most two branches")
            if (
                type(counterfactual_transition_confidence) not in (int, float)
                or not math.isfinite(counterfactual_transition_confidence)
                or not 0.5 < counterfactual_transition_confidence <= 1.0
            ):
                raise ValueError("counterfactual_transition_confidence must be explicitly set in (0.5, 1]")
        elif counterfactual_transition_confidence is not None:
            raise ValueError("counterfactual confidence requires enable_counterfactual_synthesis=True")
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
        if type(max_concurrent_prefetches) is not int or max_concurrent_prefetches < 1:
            raise ValueError("max_concurrent_prefetches must be a positive integer")
        if type(max_prefetch_buffer_bytes) is not int or max_prefetch_buffer_bytes < 1:
            raise ValueError("max_prefetch_buffer_bytes must be a positive integer")
        if type(prefetch_ttl_ms) is not int or prefetch_ttl_ms < 1:
            raise ValueError("prefetch_ttl_ms must be a positive integer")
        if type(max_session_rewrites) is not int or max_session_rewrites < 1:
            raise ValueError("max_session_rewrites must be a positive integer")
        if type(max_parallel_tools) is not int or not 2 <= max_parallel_tools <= 16:
            raise ValueError("max_parallel_tools must be between 2 and 16")
        if not 0 < parallel_failure_delta < 1:
            raise ValueError("parallel_failure_delta must be between zero and one")
        safe_tools = frozenset() if parallel_safe_tools is None else frozenset(parallel_safe_tools)
        if any(not isinstance(name, str) or not name.strip() for name in safe_tools):
            raise ValueError("parallel_safe_tools must contain non-empty tool names")
        if bayesian_state_file is not None and workspace_root is None:
            raise ValueError("bayesian_state_file requires workspace_root for context isolation")
        resolved_workspace = None
        resolved_state_file = None
        if workspace_root is not None:
            resolved_workspace = Path(workspace_root).expanduser().resolve()
            if not resolved_workspace.is_dir():
                raise ValueError("workspace_root must be an existing directory")
            resolved_state_file = workspace_bayesian_state_path(
                resolved_workspace, bayesian_state_file
            )
        protocols = frozenset({"openai", "anthropic"} if enabled_protocols is None else enabled_protocols)
        if not protocols or not protocols <= {"openai", "anthropic"}:
            raise ValueError("enabled_protocols must be a non-empty subset of openai and anthropic")
        if not 0 < header_timeout_seconds < float("inf"):
            raise ValueError("header_timeout_seconds must be finite and positive")
        if not 0 < idle_timeout_seconds < float("inf"):
            raise ValueError("idle_timeout_seconds must be finite and positive")
        if not 0 < prefetch_ready_timeout_seconds < float("inf"):
            raise ValueError("prefetch_ready_timeout_seconds must be finite and positive")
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
        self.prefetch_ready_timeout_seconds = float(prefetch_ready_timeout_seconds)
        self.max_concurrent_requests = max_concurrent_requests
        self.max_concurrent_prefetches = max_concurrent_prefetches
        self.max_prefetch_buffer_bytes = max_prefetch_buffer_bytes
        self.prefetch_ttl_seconds = prefetch_ttl_ms / 1000.0
        self.enabled_protocols = protocols
        self.parallel_safe_tools = safe_tools
        self.max_parallel_tools = max_parallel_tools
        self.parallel_failure_delta = parallel_failure_delta
        self.prefetch_compute_weight_ms_per_unit = prefetch_compute_weight_ms_per_unit
        self.workspace_root = resolved_workspace
        self.bayesian_state_file = resolved_state_file
        self.workspace_fingerprint = (
            GitWorkspaceFingerprint(resolved_workspace) if resolved_workspace is not None else None
        )
        self.output_canonicalizer = output_canonicalizer
        self.backend_lifecycle_hook = backend_lifecycle_hook
        self._active_prefetches = 0
        self._prefetch_tasks: set[asyncio.Task[None]] = set()
        self._semaphore = asyncio.Semaphore(max_concurrent_requests)
        self._server: asyncio.AbstractServer | None = None
        self._client_tasks: set[asyncio.Task[Any]] = set()
        self._janitor_task: asyncio.Task[None] | None = None
        self._tls_context = ssl.create_default_context() if parsed.scheme == "https" else None
        self.coordinator = TurnAheadProxyCoordinator(
            self,
            adaptive_gate=adaptive_gate,
            bayesian_model=bayesian_model,
            calibration_auditor=calibration_auditor,
            episode_budget_controller=episode_budget_controller,
            max_speculative_branches=max_speculative_branches,
            max_speculative_completion_tokens=max_speculative_completion_tokens,
            max_pending_turns=max_pending_turns,
            pending_ttl_seconds=pending_ttl_seconds,
            max_session_rewrites=max_session_rewrites,
            parallel_safe_tools=self.parallel_safe_tools,
            max_parallel_tools=self.max_parallel_tools,
            parallel_failure_delta=self.parallel_failure_delta,
            output_canonicalizer=output_canonicalizer,
            clean_pass_summary=clean_pass_summary,
            enable_counterfactual_synthesis=enable_counterfactual_synthesis,
            counterfactual_transition_confidence=counterfactual_transition_confidence,
            enable_session_rewrites=enable_session_rewrites,
            turn_controller=turn_controller,
        )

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
        self._janitor_task = asyncio.create_task(self._janitor())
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
        if self._janitor_task is not None:
            self._janitor_task.cancel()
            await asyncio.gather(self._janitor_task, return_exceptions=True)
            self._janitor_task = None
        await self.coordinator.close()
        prefetches = [task for task in self._prefetch_tasks if not task.done()]
        for task in prefetches:
            task.cancel()
        if prefetches:
            await asyncio.gather(*prefetches, return_exceptions=True)
        current = asyncio.current_task()
        clients = [task for task in self._client_tasks if task is not current and not task.done()]
        for task in clients:
            task.cancel()
        if clients:
            await asyncio.gather(*clients, return_exceptions=True)

    async def _janitor(self) -> None:
        try:
            while True:
                interval = min(
                    1.0,
                    max(0.01, self.prefetch_ttl_seconds / 4),
                    max(0.01, self.coordinator.pending_ttl_seconds / 4),
                )
                await asyncio.sleep(interval)
                await self.coordinator.expire()
        except asyncio.CancelledError:
            raise

    def _make_bayesian_model(self) -> BayesianOutcomeModel:
        return BayesianOutcomeModel(
            lambda call: call.context_key,
            canonicalize=self.output_canonicalizer,
            persistence_path=self.bayesian_state_file,
            workspace_fingerprint=(
                (lambda: self.workspace_fingerprint.cached_fingerprint)
                if self.workspace_fingerprint is not None
                else None
            ),
        )

    async def _handle_client(
        self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter
    ) -> None:
        current = asyncio.current_task()
        if current is not None:
            self._client_tasks.add(current)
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
            route = self._upstream_route(target)
            if route is None:
                await self._reply(client_writer, 404, {"error": "unsupported endpoint"})
                return
            upstream_path, adapter = route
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
            if any(name.lower() == "expect" for name, _ in headers):
                await self._reply(client_writer, 417, {"error": "expectation unsupported"})
                return

            await self._semaphore.acquire()
            acquired = True
            body = await asyncio.wait_for(
                client_reader.readexactly(body_length), timeout=self.header_timeout_seconds
            ) if body_length else b""
            request_body = None
            if any(
                name.lower() == "content-type" and value.split(";", 1)[0].strip().lower() == "application/json"
                for name, value in headers
            ):
                try:
                    parsed = strict_json_loads(body)
                    request_body = parsed if isinstance(parsed, dict) else None
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    request_body = None

            if self.coordinator.rewrite_session_history(request_body, headers, adapter):
                body = json.dumps(
                    request_body, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False,
                ).encode("utf-8")

            pending = self.coordinator.take_pending(request_body, headers, adapter)
            if pending is not None:
                output, _prediction_hit, candidate = await self.coordinator.observe_tool_result(
                    pending, request_body, headers, upstream_path, time.perf_counter()
                )
                if candidate is not None and output is not None:
                    await self.coordinator.cancel_losing_candidates(pending, output)
                    served, started = await self._serve_prefetch(candidate, client_writer)
                    if started:
                        response_started = True
                        await self.coordinator.finish_route(
                            pending, hit=served, output=output if served else None
                        )
                        return
                    if served:
                        await self.coordinator.finish_route(pending, hit=True, output=output)
                        return
                await self.coordinator.finish_route(pending, hit=False)

            upstream_reader, upstream_writer = await self._open_upstream(
                upstream_path, headers, body
            )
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

            observer = None
            if status == 200 and request_body is not None:
                observer = adapter.observer(
                    stream_requested=request_body.get("stream") is True
                )
            await self._relay_response_body(
                upstream_reader,
                client_writer,
                status,
                response_headers,
                body_observer=observer,
            )
            if observer is not None:
                content_type = next(
                    (value for name, value in response_headers if name.lower() == "content-type"),
                    "",
                )
                observed = observer.finish(content_type)
                await self.coordinator.register_assistant_turn(
                    request_body, headers, upstream_path, adapter, observed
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
        except asyncio.CancelledError:
            raise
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
            if current is not None:
                self._client_tasks.discard(current)

    async def _open_upstream(
        self, path: str, headers: list[tuple[str, str]], body: bytes
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                self.upstream_hostname,
                self.upstream_port,
                ssl=self._tls_context,
                server_hostname=self.upstream_hostname if self._tls_context else None,
                limit=max(8192, self.max_header_bytes + 1),
            ),
            timeout=self.header_timeout_seconds,
        )
        self._write_upstream_request(writer, path, headers, body)
        await asyncio.wait_for(writer.drain(), timeout=self.header_timeout_seconds)
        return reader, writer

    def _start_prefetch(
        self,
        pending: _PendingToolTurn,
        prediction: OutcomePrediction,
        request_body: dict[str, Any],
    ) -> _PrefetchCandidate:
        loop = asyncio.get_running_loop()
        candidate = _PrefetchCandidate(
            prediction=prediction,
            buffer=InFlightSSEBuffer(max_buffer_bytes=self.max_prefetch_buffer_bytes),
            headers_future=loop.create_future(),
            started_at=time.perf_counter(),
        )
        self._active_prefetches += 1
        candidate.task = asyncio.create_task(
            self._run_prefetch(candidate, pending, request_body)
        )
        self._prefetch_tasks.add(candidate.task)
        candidate.task.add_done_callback(self._prefetch_tasks.discard)
        return candidate

    async def _run_prefetch(
        self,
        candidate: _PrefetchCandidate,
        pending: _PendingToolTurn,
        request_body: dict[str, Any],
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            body = json.dumps(
                request_body, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
            reader, upstream_writer = await self._open_upstream(
                pending.upstream_path, pending.request_headers, body
            )
            status_line, headers = await self._read_head(reader)
            status, reason = self._parse_response_line(status_line)
            self._validate_response_framing(headers)
            content_type = next(
                (value for name, value in headers if name.lower() == "content-type"), ""
            )
            if status != 200 or "text/event-stream" not in content_type.lower():
                if not candidate.headers_future.done():
                    candidate.headers_future.set_result(None)
                await candidate.buffer.fail(RuntimeError("candidate response unavailable"))
                return
            candidate.request_id = next(
                (value for name, value in headers if name.lower() == "x-request-id"), None
            )
            if not candidate.headers_future.done():
                candidate.headers_future.set_result((status, reason, headers))
            await self._relay_response_body(
                reader, None, status, headers, body_buffer=candidate.buffer
            )
            await candidate.buffer.finish()
        except asyncio.CancelledError:
            if not candidate.headers_future.done():
                candidate.headers_future.set_result(None)
            await candidate.buffer.fail(RuntimeError("candidate cancelled"))
            raise
        except Exception:
            if not candidate.headers_future.done():
                candidate.headers_future.set_result(None)
            await candidate.buffer.fail(RuntimeError("candidate upstream failed"))
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
                try:
                    await upstream_writer.wait_closed()
                except (ConnectionError, BrokenPipeError, ssl.SSLError):
                    pass
            self._release_prefetch_slot(candidate)

    def _release_prefetch_slot(self, candidate: _PrefetchCandidate) -> None:
        if not candidate.slot_released:
            candidate.slot_released = True
            self._active_prefetches = max(0, self._active_prefetches - 1)

    async def _cancel_prefetch(self, candidate: _PrefetchCandidate) -> None:
        if candidate.cancelled:
            return
        candidate.cancelled = True
        task = candidate.task
        was_running = task is not None and task is not asyncio.current_task() and not task.done()
        if was_running:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._release_prefetch_slot(candidate)
        if not candidate.headers_future.done():
            candidate.headers_future.set_result(None)
        await candidate.buffer.abort()
        hook = self.backend_lifecycle_hook
        if was_running and hook is not None and candidate.request_id:
            try:
                await asyncio.wait_for(
                    hook.on_preemptive_abort(candidate.request_id), timeout=2.0
                )
            except Exception:
                pass

    async def _serve_prefetch(
        self, candidate: _PrefetchCandidate, client_writer: asyncio.StreamWriter
    ) -> tuple[bool, bool]:
        """Return (served_as_candidate, response_headers_started)."""
        started = False
        try:
            response = await asyncio.wait_for(
                asyncio.shield(candidate.headers_future), timeout=self.prefetch_ready_timeout_seconds
            )
            if response is None:
                return False, False
            status, reason, headers = response
            if candidate.buffer.first_byte_at is not None:
                lead_ms = max(0.0, (time.perf_counter() - candidate.buffer.first_byte_at) * 1000)
                self.coordinator.stats["prefetch_ready_lead_ms"] += lead_ms
                self.coordinator.stats["prefetch_ready_lead_samples"] += 1
            iterator = candidate.buffer.iter_chunks()
            try:
                first_chunk = await asyncio.wait_for(
                    iterator.__anext__(), timeout=self.prefetch_ready_timeout_seconds
                )
            except StopAsyncIteration:
                return False, False
            if candidate.buffer.error is not None:
                return False, False
            self._write_downstream_response(client_writer, status, reason, headers)
            started = True
            await client_writer.drain()
            if first_chunk is not None:
                client_writer.write(first_chunk)
                await client_writer.drain()
                async for chunk in iterator:
                    client_writer.write(chunk)
                    await client_writer.drain()
            return True, True
        except Exception:
            return False, started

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

    def _upstream_route(
        self, target: str
    ) -> tuple[str, WireFormatAdapter] | None:
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc or parsed.fragment or not parsed.path.startswith("/"):
            return None
        adapter = None
        suffix = None
        for endpoint, candidate_adapter in FORMATS_BY_PATH.items():
            if candidate_adapter.protocol_name not in self.enabled_protocols:
                continue
            if parsed.path in {endpoint, f"/v1{endpoint}"}:
                suffix, adapter = endpoint, candidate_adapter
                break
        if suffix is None or adapter is None:
            return None
        path = f"{self.upstream_prefix}{suffix}" or suffix
        return (f"{path}?{parsed.query}" if parsed.query else path), adapter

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
                "host", "content-length", "transfer-encoding", "expect", "trailer",
                _WORKSPACE_DIGEST_HEADER,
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

    async def _emit_body_bytes(
        self,
        client_writer: asyncio.StreamWriter | None,
        body_buffer: InFlightSSEBuffer | None,
        data: bytes,
    ) -> None:
        if body_buffer is not None:
            await body_buffer.feed(data)
        elif client_writer is not None:
            client_writer.write(data)
            await asyncio.wait_for(client_writer.drain(), timeout=self.idle_timeout_seconds)
        else:
            raise RuntimeError("response body has no sink")

    async def _relay_response_body(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter | None,
        status: int,
        headers: list[tuple[str, str]],
        *,
        body_buffer: InFlightSSEBuffer | None = None,
        body_observer: Any | None = None,
    ) -> None:
        if status in {204, 304}:
            return
        transfer_encodings = [
            token.strip().lower()
            for name, value in headers if name.lower() == "transfer-encoding"
            for token in value.split(",") if token.strip()
        ]
        lengths = [value for name, value in headers if name.lower() == "content-length"]
        if transfer_encodings:
            if transfer_encodings[-1] != "chunked":
                raise ValueError("unsupported upstream transfer encoding")
            await self._relay_chunked(
                upstream_reader, client_writer, body_buffer=body_buffer,
                body_observer=body_observer,
            )
            return
        if lengths:
            remaining: int | None = int(lengths[0])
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
            if body_observer is not None:
                body_observer.feed(chunk)
            await self._emit_body_bytes(client_writer, body_buffer, chunk)

    async def _relay_chunked(
        self,
        upstream_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter | None,
        *,
        body_buffer: InFlightSSEBuffer | None = None,
        body_observer: Any | None = None,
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
            await self._emit_body_bytes(client_writer, body_buffer, line)
            if size == 0:
                while True:
                    trailer = await asyncio.wait_for(
                        upstream_reader.readline(), timeout=self.idle_timeout_seconds
                    )
                    trailer_bytes += len(trailer)
                    if trailer_bytes > self.max_header_bytes or not trailer.endswith(b"\r\n"):
                        raise ValueError("malformed chunk trailers")
                    await self._emit_body_bytes(client_writer, body_buffer, trailer)
                    if trailer == b"\r\n":
                        return
            else:
                remaining = size
                while remaining:
                    piece = await asyncio.wait_for(
                        upstream_reader.readexactly(min(remaining, 64 * 1024)),
                        timeout=self.idle_timeout_seconds,
                    )
                    remaining -= len(piece)
                    if body_observer is not None:
                        body_observer.feed(piece)
                    await self._emit_body_bytes(client_writer, body_buffer, piece)
                terminator = await asyncio.wait_for(
                    upstream_reader.readexactly(2), timeout=self.idle_timeout_seconds
                )
                if terminator != b"\r\n":
                    raise ValueError("malformed chunk terminator")
                await self._emit_body_bytes(client_writer, body_buffer, terminator)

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
