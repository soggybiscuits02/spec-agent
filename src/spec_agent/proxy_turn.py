"""Strict OpenAI Chat Completions turn parsing for proxy coordination."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


class DuplicateJSONKey(ValueError):
    pass


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKey("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-standard JSON constant")


def strict_json_loads(data: bytes | str) -> Any:
    if isinstance(data, bytes):
        data = data.decode("utf-8", errors="strict")
    return json.loads(
        data,
        object_pairs_hook=_object_without_duplicates,
        parse_constant=_reject_constant,
    )


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ContextualToolCall:
    name: str
    arguments: dict[str, Any]
    context_key: str | None


@dataclass(frozen=True)
class ObservedToolTurn:
    assistant_message: dict[str, Any]
    tool_call_id: str
    call: ContextualToolCall


def _tool_turn_from_message(message: Any) -> ObservedToolTurn | None:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    tool_call = calls[0]
    if not isinstance(tool_call, dict):
        return None
    call_id = tool_call.get("id")
    function = tool_call.get("function")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(function, dict)
        or not isinstance(function.get("name"), str)
        or not function["name"]
    ):
        return None
    raw_arguments = function.get("arguments")
    if isinstance(raw_arguments, str):
        try:
            arguments = strict_json_loads(raw_arguments)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None
    else:
        arguments = raw_arguments
    if not isinstance(arguments, dict):
        return None
    return ObservedToolTurn(
        assistant_message=message,
        tool_call_id=call_id,
        call=ContextualToolCall(function["name"], arguments, None),
    )


class ChatCompletionResponseObserver:
    """Bounded copy parser; original upstream response bytes are never changed."""

    def __init__(self, *, stream_requested: bool, max_observed_bytes: int = 256 * 1024) -> None:
        self.stream_requested = stream_requested
        self.max_observed_bytes = max_observed_bytes
        self._body = bytearray()
        self._overflow = False

    def feed(self, payload: bytes) -> None:
        if self._overflow:
            return
        if len(self._body) + len(payload) > self.max_observed_bytes:
            self._overflow = True
            self._body.clear()
            return
        self._body.extend(payload)

    def finish(self, content_type: str) -> ObservedToolTurn | None:
        if self._overflow:
            return None
        if self.stream_requested:
            if "text/event-stream" not in content_type.lower():
                return None
            return self._parse_sse(bytes(self._body))
        if "json" not in content_type.lower():
            return None
        try:
            response = strict_json_loads(bytes(self._body))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None
        choices = response.get("choices") if isinstance(response, dict) else None
        if not isinstance(choices, list) or len(choices) != 1:
            return None
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("finish_reason") != "tool_calls":
            return None
        return _tool_turn_from_message(choice.get("message"))

    def _parse_sse(self, body: bytes) -> ObservedToolTurn | None:
        try:
            text = body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        calls: dict[int, dict[str, str]] = {}
        content: list[str] = []
        content_seen = False
        finish_reason: str | None = None
        saw_done = False
        unsupported = False
        # The body is size-limited, so splitting complete SSE events is bounded.
        for event in text.replace("\r\n", "\n").split("\n\n"):
            data_lines = [line[5:].lstrip(" ") for line in event.split("\n") if line.startswith("data:")]
            if not data_lines:
                continue
            data = "\n".join(data_lines)
            if data.strip() == "[DONE]":
                saw_done = True
                continue
            try:
                chunk = strict_json_loads(data)
            except (json.JSONDecodeError, ValueError):
                unsupported = True
                continue
            if not isinstance(chunk, dict):
                unsupported = True
                continue
            choices = chunk.get("choices")
            if not isinstance(choices, list):
                # Usage-only final chunks are valid and do not affect tool parsing.
                if "usage" in chunk and choices == []:
                    continue
                unsupported = True
                continue
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    unsupported = True
                    continue
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                if set(delta) - {"role", "content", "tool_calls"}:
                    unsupported = True
                fragment = delta.get("content")
                if isinstance(fragment, str):
                    content_seen = True
                    content.append(fragment)
                tool_deltas = delta.get("tool_calls", [])
                if not isinstance(tool_deltas, list):
                    unsupported = True
                    continue
                for item in tool_deltas:
                    if not isinstance(item, dict):
                        unsupported = True
                        continue
                    index = item.get("index")
                    if type(index) is not int or index < 0:
                        unsupported = True
                        continue
                    if set(item) - {"index", "id", "type", "function"}:
                        unsupported = True
                    record = calls.setdefault(index, {"id": "", "type": "", "name": "", "arguments": ""})
                    for key in ("id", "type"):
                        part = item.get(key)
                        if isinstance(part, str):
                            record[key] += part
                    function = item.get("function")
                    if function is not None:
                        if not isinstance(function, dict) or set(function) - {"name", "arguments"}:
                            unsupported = True
                            continue
                        for key in ("name", "arguments"):
                            part = function.get(key)
                            if isinstance(part, str):
                                record[key] += part
        if unsupported or not saw_done or finish_reason != "tool_calls" or len(calls) != 1:
            return None
        index, item = next(iter(calls.items()))
        if item["type"] not in {"", "function"} or not item["id"] or not item["name"]:
            return None
        try:
            arguments = strict_json_loads(item["arguments"])
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return None
        if not isinstance(arguments, dict):
            return None
        assistant_message = {
            "role": "assistant",
            "content": "".join(content) if content_seen else None,
            "tool_calls": [{
                "id": item["id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }],
        }
        return _tool_turn_from_message(assistant_message)
