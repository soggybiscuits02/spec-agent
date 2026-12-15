"""Adapters for OpenAI-compatible asynchronous chat-completion clients.

Works with the ``AsyncOpenAI`` client from ``openai`` and with compatible local
vLLM servers. The provider remains optional; install ``.[openai]`` from the source checkout.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Awaitable, Mapping

from spec_agent.core.engine import History, ToolCall
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.models.lifecycle import BackendLifecycleHook
from spec_agent.models.streaming_json import JsonObjectStreamDetector


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def _usage_snapshot(response: Any, model: str) -> dict[str, Any] | None:
    """Extract optional provider token/cache counters without assuming support."""
    usage = _field(response, "usage")
    if usage is None:
        return None

    result: dict[str, Any] = {"model": model}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = _field(usage, field)
        if count is not None:
            result[field] = count
    details = _field(usage, "prompt_tokens_details")
    cached = _field(details, "cached_tokens") if details is not None else None
    if cached is None:
        cached = _field(usage, "cached_tokens")
    if cached is not None:
        result["cached_prompt_tokens"] = cached
    return result


class OpenAICompatibleTarget:
    """Translate the runtime's compact transcript into chat completions.

    Tool calls are requested through the standard function-calling interface.
    With ``streaming=True`` the adapter accumulates SSE deltas, records TTFT and
    emitted chunk counts, and closes the stream in ``finally`` on cancellation.
    Tool-call JSON is buffered and validated only after stream completion; this
    adapter does not dispatch partial arguments. An optional lifecycle hook can
    receive a request identifier extracted from chunks (by default, the chunk
    ``id``); deployments must verify/map that identifier to their control API.
    Provider-side abort and token billing remain endpoint-specific.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        temperature: float = 0.0,
        streaming: bool = False,
        include_stream_usage: bool = False,
        max_stream_tool_argument_chars: int = 128_000,
        max_stream_content_chars: int = 4_000_000,
        max_stream_chunks: int = 100_000,
        max_completion_tokens: int | None = None,
        backend_lifecycle_hook: BackendLifecycleHook | None = None,
        request_id_extractor: Callable[[Any], str | None] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        if min(max_stream_tool_argument_chars, max_stream_content_chars, max_stream_chunks) < 1:
            raise ValueError("stream size and chunk limits must be positive")
        if max_completion_tokens is not None and (
            type(max_completion_tokens) is not int or max_completion_tokens < 1
        ):
            raise ValueError("max_completion_tokens must be a positive integer")
        self.streaming = streaming
        self.include_stream_usage = include_stream_usage
        self.max_stream_tool_argument_chars = max_stream_tool_argument_chars
        self.max_stream_content_chars = max_stream_content_chars
        self.max_stream_chunks = max_stream_chunks
        self.max_completion_tokens = max_completion_tokens
        self.backend_lifecycle_hook = backend_lifecycle_hook
        self.request_id_extractor = request_id_extractor or (lambda chunk: _field(chunk, "id"))
        self.tool_schemas = [dict(schema) for schema in tools] if tools is not None else None
        self._native_tool_names = frozenset(
            _field(_field(schema, "function"), "name") for schema in self.tool_schemas or ()
            if isinstance(_field(_field(schema, "function"), "name"), str)
        )
        if self.tool_schemas is not None and (
            not self.tool_schemas
            or len(self._native_tool_names) != len(self.tool_schemas)
        ):
            raise ValueError("tools must contain uniquely named OpenAI function schemas")
        self.usage_records: list[dict[str, Any]] = []

    async def __call__(self, history: History) -> Mapping[str, Any]:
        return await self._complete(history)

    async def call_with_early_dispatch(
        self,
        history: History,
        callback: Callable[[ToolCall], Awaitable[None]],
        safe_tool_names: frozenset[str],
    ) -> Mapping[str, Any]:
        """Stream a first-turn call and notify once a safe tool JSON object closes."""
        return await self._complete(history, callback, safe_tool_names)

    async def _complete(
        self,
        history: History,
        early_callback: Callable[[ToolCall], Awaitable[None]] | None = None,
        safe_tool_names: frozenset[str] = frozenset(),
    ) -> Mapping[str, Any]:
        request_started = time.perf_counter()
        phase = "continuation" if history and history[-1].get("role") == "tool" else "tool_call"
        request: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(history, native_tools=self.tool_schemas is not None),
            "tools": self.tool_schemas if self.tool_schemas is not None else [{
                "type": "function",
                "function": {
                    "name": "agent_tool",
                    "description": "Choose the next tool and provide its JSON arguments.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["name", "arguments"],
                    },
                },
            }],
            "tool_choice": (
                "none" if phase == "continuation"
                else "required" if self.tool_schemas is None
                else "auto"
            ),
            "temperature": self.temperature,
        }
        if self.max_completion_tokens is not None:
            request["max_tokens"] = self.max_completion_tokens
        if self.streaming:
            return await self._stream_completion(
                request,
                phase,
                request_started,
                early_callback=early_callback if phase == "tool_call" else None,
                safe_tool_names=safe_tool_names,
                native_tool_names=self._native_tool_names,
            )

        response = await self.client.chat.completions.create(**request)
        usage = _usage_snapshot(response, self.model) or {"model": self.model}
        usage.update({
            "request_latency_ms": (time.perf_counter() - request_started) * 1000,
            "phase": phase,
            "streaming": False,
        })
        self.usage_records.append(usage)
        return self._parse_message(response.choices[0].message, native_tool_names=self._native_tool_names)

    async def _stream_completion(
        self,
        request: dict[str, Any],
        phase: str,
        request_started: float,
        *,
        early_callback: Callable[[ToolCall], Awaitable[None]] | None = None,
        safe_tool_names: frozenset[str] = frozenset(),
        native_tool_names: frozenset[str] = frozenset(),
    ) -> Mapping[str, Any]:
        stream_request = {**request, "stream": True}
        if self.include_stream_usage:
            stream_request["stream_options"] = {"include_usage": True}
        stream = await self.client.chat.completions.create(**stream_request)
        record: dict[str, Any] = {
            "model": self.model,
            "phase": phase,
            "streaming": True,
            "chunks_received": 0,
            "chunks_with_output": 0,
            "emitted_chunks_before_cancel": 0,
            "ttft_ms": None,
            "cancelled": False,
            "provider_usage_received": False,
            "stream_close_completed": False,
            "control_plane_abort_requested": False,
            "early_dispatch_started": False,
        }
        content_parts: list[str] = []
        content_characters = 0
        tool_fragments: dict[int, dict[str, str]] = {}
        argument_detectors: dict[int, JsonObjectStreamDetector] = {}
        early_dispatched: set[int] = set()
        try:
            async for chunk in stream:
                request_id = self.request_id_extractor(chunk)
                if isinstance(request_id, str) and request_id:
                    record["request_id"] = request_id
                record["chunks_received"] += 1
                if record["chunks_received"] > self.max_stream_chunks:
                    raise ValueError("stream exceeded max_stream_chunks")
                usage = _usage_snapshot(chunk, self.model)
                if usage is not None:
                    record.update(usage)
                    record["provider_usage_received"] = True
                choices = _field(chunk, "choices") or []
                for choice in choices:
                    finish_reason = _field(choice, "finish_reason")
                    if isinstance(finish_reason, str) and finish_reason:
                        record["finish_reason"] = finish_reason
                    delta = _field(choice, "delta")
                    if delta is None:
                        continue
                    output_seen = False
                    text = _field(delta, "content")
                    if isinstance(text, str) and text:
                        content_parts.append(text)
                        content_characters += len(text)
                        if content_characters > self.max_stream_content_chars:
                            raise ValueError("stream exceeded max_stream_content_chars")
                        output_seen = True
                    fragments = _field(delta, "tool_calls") or []
                    for fragment in fragments:
                        index = _field(fragment, "index")
                        if not isinstance(index, int):
                            index = 0
                        state = tool_fragments.setdefault(index, {"name": "", "arguments": ""})
                        function = _field(fragment, "function")
                        name = _field(function, "name") if function is not None else None
                        arguments = _field(function, "arguments") if function is not None else None
                        if isinstance(name, str):
                            state["name"] += name
                        detector = argument_detectors.setdefault(index, JsonObjectStreamDetector())
                        if isinstance(arguments, str):
                            state["arguments"] += arguments
                            if len(state["arguments"]) > self.max_stream_tool_argument_chars:
                                raise ValueError("stream exceeded max_stream_tool_argument_chars")
                            detector.feed(arguments)
                        if (
                            early_callback is not None
                            and index not in early_dispatched
                            and detector.complete
                            and (
                                state["name"] == "agent_tool"
                                if not native_tool_names
                                else state["name"] in native_tool_names
                            )
                        ):
                            early_dispatched.add(index)
                            try:
                                early_call = self._parse_function_call(
                                    state["name"], state["arguments"], native_tool_names
                                )
                                if early_call.name in safe_tool_names:
                                    await early_callback(early_call)
                                    record["early_dispatch_started"] = True
                                    record["early_dispatch_tool"] = early_call.name
                                    record["early_dispatch_ms"] = (
                                        time.perf_counter() - request_started
                                    ) * 1000
                            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                                record["early_dispatch_error"] = f"{type(exc).__name__}: {exc}"
                        output_seen = output_seen or bool(name or arguments)
                    if output_seen:
                        record["chunks_with_output"] += 1
                        record["emitted_chunks_before_cancel"] += 1
                        if record["ttft_ms"] is None:
                            record["ttft_ms"] = (time.perf_counter() - request_started) * 1000
        except asyncio.CancelledError:
            record["cancelled"] = True
            raise
        finally:
            record["request_latency_ms"] = (time.perf_counter() - request_started) * 1000
            closer = getattr(stream, "aclose", None) or getattr(stream, "close", None)
            if callable(closer):
                try:
                    close_result = closer()
                    if inspect.isawaitable(close_result):
                        await close_result
                    record["stream_close_completed"] = True
                except Exception as exc:
                    record["stream_close_error"] = f"{type(exc).__name__}: {exc}"
            if record["cancelled"] and self.backend_lifecycle_hook is not None:
                request_id = record.get("request_id")
                if request_id:
                    try:
                        await self.backend_lifecycle_hook.on_preemptive_abort(request_id)
                        record["control_plane_abort_requested"] = True
                    except Exception as exc:
                        record["control_plane_abort_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    record["control_plane_abort_error"] = "stream did not expose a request id"
            self.usage_records.append(record)

        if tool_fragments:
            if len(tool_fragments) != 1:
                raise ValueError("stream returned multiple tool calls; exactly one is supported")
            if (
                record["early_dispatch_started"]
                and record.get("finish_reason") != "tool_calls"
            ):
                raise ValueError("early-dispatched stream did not finish with tool_calls")
            function_call = next(iter(tool_fragments.values()))
            try:
                parsed_call = self._parse_function_call(
                    function_call["name"], function_call["arguments"], native_tool_names
                )
                return {"tool": parsed_call.name, "args": parsed_call.arguments}
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError("model returned an invalid streamed agent_tool payload") from exc
        return {"content": "".join(content_parts)}

    @staticmethod
    def _tool_call_payload(arguments: str) -> ToolCall:
        def reject_non_json_constant(value: str) -> None:
            raise ValueError(f"non-RFC-8259 JSON constant: {value}")

        payload = json.loads(arguments, parse_constant=reject_non_json_constant)
        if not isinstance(payload, dict):
            raise ValueError("agent_tool payload must be a JSON object")
        name = payload.get("name")
        call_arguments = payload.get("arguments", {})
        if not isinstance(name, str) or not name or not isinstance(call_arguments, dict):
            raise ValueError("agent_tool payload must contain a tool name and object arguments")
        return ToolCall(name, call_arguments)

    @staticmethod
    def _parse_function_call(name: str, arguments: str, native_tool_names: frozenset[str]) -> ToolCall:
        if native_tool_names:
            if name not in native_tool_names:
                raise ValueError("model returned an unregistered function name")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                raise ValueError("native function arguments must be a JSON object")
            return ToolCall(name, parsed)
        # Older OpenAI-compatible test doubles omitted function.name for the
        # synthetic wrapper; real wire responses include it.
        if name not in (None, "agent_tool"):
            raise ValueError("model returned an unregistered function name")
        return OpenAICompatibleTarget._tool_call_payload(arguments)

    @staticmethod
    def _parse_message(message: Any, *, native_tool_names: frozenset[str] = frozenset()) -> Mapping[str, Any]:
        calls = _field(message, "tool_calls")
        if calls:
            try:
                function = _field(calls[0], "function")
                parsed_call = OpenAICompatibleTarget._parse_function_call(
                    _field(function, "name"), _field(function, "arguments"), native_tool_names
                )
                return {"tool": parsed_call.name, "args": parsed_call.arguments}
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError("model returned an invalid tool call") from exc
        return {"content": _field(message, "content") or ""}

    @staticmethod
    def _messages(history: History, *, native_tools: bool = False) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        pending_call_id: str | None = None
        call_number = 0
        for record in history:
            role = record.get("role")
            if role == "assistant" and "tool_call" in record:
                call_number += 1
                call = record["tool_call"]
                pending_call_id = f"spec-agent-{call_number}"
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": pending_call_id,
                        "type": "function",
                        "function": {
                            "name": call["name"] if native_tools else "agent_tool",
                            "arguments": json.dumps(
                                call["arguments"]
                                if native_tools
                                else {"name": call["name"], "arguments": call["arguments"]}
                            ),
                        },
                    }],
                })
            elif role == "tool":
                messages.append({
                    "role": "tool",
                    "tool_call_id": pending_call_id or f"spec-agent-{call_number}",
                    "content": str(record.get("content", "")),
                })
                pending_call_id = None
            else:
                messages.append({"role": role, "content": record.get("content", "")})
        return messages


class CallableWorldModel:
    """Adapt any async prediction callable to the runtime world-model protocol."""

    def __init__(self, predict: Any) -> None:
        self.predict = predict

    async def __call__(self, tool_call: ToolCall, history: History) -> str:
        result = await self.predict(tool_call, history)
        if not isinstance(result, str):
            raise TypeError("world-model prediction must be a string")
        return result


class OpenAICompatibleWorldModel:
    """Use a small OpenAI-compatible chat model to predict a tool response.

    The prediction is plain text and remains untrusted until verified against
    the real tool result. Keep the supplied history minimal: it may contain
    private application context and is sent to the configured model endpoint.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        temperature: float = 0.0,
        context_fingerprint: Callable[[ToolCall], str | None] | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.context_fingerprint = context_fingerprint
        self.usage_records: list[dict[str, Any]] = []

    def _request_context(self, tool_call: ToolCall) -> dict[str, Any]:
        request: dict[str, Any] = {
            "tool": tool_call.name,
            "arguments": tool_call.arguments,
        }
        if self.context_fingerprint is not None:
            digest = self.context_fingerprint(tool_call)
            if digest is not None:
                request["workspace_digest"] = digest
        return request

    async def __call__(self, tool_call: ToolCall, history: History) -> str:
        request = self._request_context(tool_call)
        request_started = time.perf_counter()
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Predict the exact text output of the requested tool using only the "
                        "provided context. Do not execute tools. If the result is uncertain, "
                        "return a concise uncertainty marker rather than inventing facts. "
                        "Return only the predicted output text."
                    ),
                },
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ],
            temperature=self.temperature,
        )
        usage = _usage_snapshot(response, self.model) or {"model": self.model}
        usage["request_latency_ms"] = (time.perf_counter() - request_started) * 1000
        usage["phase"] = "prediction"
        self.usage_records.append(usage)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("world model returned no text prediction")
        return content

    async def predict_outcomes(
        self, tool_call: ToolCall, history: History, top_k: int
    ) -> list[OutcomePrediction]:
        """Ask the model for a bounded JSON outcome tree.

        Model-reported probabilities are uncalibrated suggestions. The engine
        verifies every branch against the real output and corrects if none
        match; callers should benchmark inference amplification before using
        ``top_k > 1``.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        request = self._request_context(tool_call)
        request["maximum_outcomes"] = top_k
        request_started = time.perf_counter()
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Predict up to the requested number of plausible exact text outputs for "
                        "the tool. Do not execute it and do not invent facts. Return only a JSON "
                        "object with an 'outcomes' array; each entry has string 'output' and "
                        "numeric 'probability' between zero and one. The listed probabilities "
                        "must sum to at most one; leave residual probability for unknown outcomes. "
                        "Use an empty array when uncertain. These probabilities are estimates, "
                        "not guarantees."
                    ),
                },
                {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
            ],
            temperature=self.temperature,
        )
        usage = _usage_snapshot(response, self.model) or {"model": self.model}
        usage["request_latency_ms"] = (time.perf_counter() - request_started) * 1000
        usage["phase"] = "prediction_tree"
        self.usage_records.append(usage)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("world model returned no outcome tree")
        try:
            payload = json.loads(content)
            raw_outcomes = payload["outcomes"]
            if not isinstance(raw_outcomes, list) or len(raw_outcomes) > top_k:
                raise ValueError
            outcomes = [
                OutcomePrediction(item["output"], item["probability"])
                for item in raw_outcomes
            ]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("world model returned an invalid outcome tree") from exc
        return outcomes
