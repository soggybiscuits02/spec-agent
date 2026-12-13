"""Strict OpenAI Chat Completions turn parsing for proxy coordination."""

from __future__ import annotations

import copy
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
    assistant_message: Any
    tool_call_id: str
    call: ContextualToolCall


@dataclass(frozen=True)
class ObservedToolBatch:
    assistant_message: Any
    tool_call_ids: tuple[str, ...]
    calls: tuple[ContextualToolCall, ...]


def _tool_turn_from_message(message: Any) -> ObservedToolTurn | ObservedToolBatch | None:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list) or not 1 <= len(raw_calls) <= 16:
        return None
    tool_ids: list[str] = []
    calls: list[ContextualToolCall] = []
    for tool_call in raw_calls:
        if not isinstance(tool_call, dict):
            return None
        call_id = tool_call.get("id")
        function = tool_call.get("function")
        if (
            not isinstance(call_id, str) or not call_id
            or not isinstance(function, dict)
            or not isinstance(function.get("name"), str) or not function["name"]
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
        tool_ids.append(call_id)
        calls.append(ContextualToolCall(function["name"], arguments, None))
    if len(set(tool_ids)) != len(tool_ids):
        return None
    if len(calls) == 1:
        return ObservedToolTurn(message, tool_ids[0], calls[0])
    return ObservedToolBatch(message, tuple(tool_ids), tuple(calls))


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

    def finish(self, content_type: str) -> ObservedToolTurn | ObservedToolBatch | None:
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

    def _parse_sse(self, body: bytes) -> ObservedToolTurn | ObservedToolBatch | None:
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
        if unsupported or not saw_done or finish_reason != "tool_calls" or not 1 <= len(calls) <= 16:
            return None
        tool_calls: list[dict[str, Any]] = []
        for index in sorted(calls):
            item = calls[index]
            if item["type"] not in {"", "function"} or not item["id"] or not item["name"]:
                return None
            try:
                arguments = strict_json_loads(item["arguments"])
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return None
            if not isinstance(arguments, dict):
                return None
            tool_calls.append({
                "id": item["id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            })
        assistant_message = {
            "role": "assistant",
            "content": "".join(content) if content_seen else None,
            "tool_calls": tool_calls,
        }
        return _tool_turn_from_message(assistant_message)


def _responses_tool_turn(response: Any) -> ObservedToolTurn | ObservedToolBatch | None:
    if not isinstance(response, dict) or response.get("status") not in {None, "completed"}:
        return None
    output = response.get("output")
    if not isinstance(output, list) or not output or any(not isinstance(item, dict) for item in output):
        return None
    calls: list[ContextualToolCall] = []
    call_ids: list[str] = []
    for item in output:
        if item.get("type") != "function_call":
            continue
        call_id = item.get("call_id")
        name = item.get("name")
        raw_arguments = item.get("arguments")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            return None
        if isinstance(raw_arguments, str):
            try:
                arguments = strict_json_loads(raw_arguments)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return None
        else:
            arguments = raw_arguments
        if not isinstance(arguments, dict):
            return None
        call_ids.append(call_id)
        calls.append(ContextualToolCall(name, arguments, None))
    if not calls or len(set(call_ids)) != len(call_ids):
        return None
    # Preserve the complete response output sequence: clients may need to echo
    # reasoning or message items alongside function calls in stateless input.
    assistant_items = copy.deepcopy(output)
    if len(calls) == 1:
        return ObservedToolTurn(assistant_items, call_ids[0], calls[0])
    return ObservedToolBatch(assistant_items, tuple(call_ids), tuple(calls))


class ResponsesAPIResponseObserver:
    """Bounded observer for completed OpenAI Responses JSON and SSE replies."""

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

    def finish(self, content_type: str) -> ObservedToolTurn | ObservedToolBatch | None:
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
        return _responses_tool_turn(response)

    def _parse_sse(self, body: bytes) -> ObservedToolTurn | ObservedToolBatch | None:
        try:
            text = body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        completed: Any = None
        completed_seen = False
        output_items: dict[int, Any] = {}
        for event in text.replace("\r\n", "\n").split("\n\n"):
            event_name = ""
            data_lines: list[str] = []
            for line in event.split("\n"):
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if not data_lines:
                continue
            try:
                payload = strict_json_loads("\n".join(data_lines))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return None
            if event_name == "response.output_item.done" or (
                isinstance(payload, dict) and payload.get("type") == "response.output_item.done"
            ):
                if not isinstance(payload, dict):
                    return None
                index = payload.get("output_index")
                item = payload.get("item")
                if type(index) is not int or index < 0 or not isinstance(item, dict) or index in output_items:
                    return None
                output_items[index] = item
            elif event_name == "response.completed" or (
                isinstance(payload, dict) and payload.get("type") == "response.completed"
            ):
                if completed_seen or not isinstance(payload, dict):
                    return None
                completed = payload.get("response")
                completed_seen = True
            elif event_name in {"response.failed", "response.incomplete"} or (
                isinstance(payload, dict)
                and payload.get("type") in {"response.failed", "response.incomplete"}
            ):
                return None
        if not completed_seen or not isinstance(completed, dict):
            return None
        if output_items:
            ordered_items = [output_items[index] for index in sorted(output_items)]
            response_output = completed.get("output")
            if isinstance(response_output, list) and response_output != ordered_items:
                return None
            if not isinstance(response_output, list):
                completed = {**completed, "output": ordered_items}
        return _responses_tool_turn(completed)


def _anthropic_tool_turn_from_message(message: Any) -> ObservedToolTurn | ObservedToolBatch | None:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return None
    content = message.get("content")
    if not isinstance(content, list):
        return None
    tool_blocks: list[dict[str, Any]] = []
    normalized_blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            return None
        if block.get("type") == "text" and isinstance(block.get("text"), str):
            if set(block) - {"type", "text"}:
                return None
            normalized_blocks.append({"type": "text", "text": block["text"]})
        elif block.get("type") == "tool_use":
            if set(block) - {"type", "id", "name", "input"}:
                return None
            if (
                not isinstance(block.get("id"), str) or not block["id"]
                or not isinstance(block.get("name"), str) or not block["name"]
                or not isinstance(block.get("input"), dict)
            ):
                return None
            tool_blocks.append(block)
            normalized_blocks.append({
                "type": "tool_use",
                "id": block["id"],
                "name": block["name"],
                "input": block["input"],
            })
        else:
            # Thinking, server tools, images, citations, and unknown blocks are
            # valid protocol features but intentionally outside this adapter's
            # first exact-match slice.
            return None
    if not 1 <= len(tool_blocks) <= 16:
        return None
    tool_ids = tuple(block["id"] for block in tool_blocks)
    if len(set(tool_ids)) != len(tool_ids):
        return None
    calls = tuple(
        ContextualToolCall(block["name"], block["input"], None)
        for block in tool_blocks
    )
    assistant_message = {"role": "assistant", "content": normalized_blocks}
    if len(calls) == 1:
        return ObservedToolTurn(assistant_message, tool_ids[0], calls[0])
    return ObservedToolBatch(assistant_message, tool_ids, calls)


class AnthropicMessagesResponseObserver:
    """Bounded observer for Anthropic Messages JSON and SSE tool-use turns."""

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

    def finish(self, content_type: str) -> ObservedToolTurn | ObservedToolBatch | None:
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
        if not isinstance(response, dict) or response.get("stop_reason") != "tool_use":
            return None
        return _anthropic_tool_turn_from_message(response)

    def _parse_sse(self, body: bytes) -> ObservedToolTurn | ObservedToolBatch | None:
        try:
            text = body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        blocks: dict[int, dict[str, Any]] = {}
        input_fragments: dict[int, list[str]] = {}
        stop_reason: str | None = None
        saw_message_start = False
        saw_message_stop = False
        unsupported = False
        for event in text.replace("\r\n", "\n").split("\n\n"):
            event_type: str | None = None
            data_lines: list[str] = []
            for line in event.split("\n"):
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if not data_lines:
                continue
            try:
                data = strict_json_loads("\n".join(data_lines))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                unsupported = True
                continue
            if not isinstance(data, dict):
                unsupported = True
                continue
            if event_type == "ping":
                continue
            if event_type == "message_start":
                message = data.get("message")
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    unsupported = True
                else:
                    saw_message_start = True
            elif event_type == "content_block_start":
                index = data.get("index")
                block = data.get("content_block")
                if type(index) is not int or index < 0 or index in blocks or not isinstance(block, dict):
                    unsupported = True
                    continue
                kind = block.get("type")
                if kind == "text" and isinstance(block.get("text"), str):
                    if set(block) - {"type", "text"}:
                        unsupported = True
                    blocks[index] = {"type": "text", "text": block["text"]}
                elif kind == "tool_use":
                    if (
                        set(block) - {"type", "id", "name", "input"}
                        or not isinstance(block.get("id"), str)
                        or not isinstance(block.get("name"), str)
                        or not isinstance(block.get("input"), dict)
                    ):
                        unsupported = True
                        continue
                    blocks[index] = {
                        "type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "input": block["input"],
                    }
                    input_fragments[index] = []
                else:
                    unsupported = True
            elif event_type == "content_block_delta":
                index = data.get("index")
                delta = data.get("delta")
                if type(index) is not int or index not in blocks or not isinstance(delta, dict):
                    unsupported = True
                    continue
                if delta.get("type") == "text_delta" and blocks[index].get("type") == "text":
                    if set(delta) != {"type", "text"} or not isinstance(delta.get("text"), str):
                        unsupported = True
                    else:
                        blocks[index]["text"] += delta["text"]
                elif delta.get("type") == "input_json_delta" and blocks[index].get("type") == "tool_use":
                    if set(delta) != {"type", "partial_json"} or not isinstance(delta.get("partial_json"), str):
                        unsupported = True
                    else:
                        input_fragments[index].append(delta["partial_json"])
                else:
                    unsupported = True
            elif event_type == "content_block_stop":
                index = data.get("index")
                if type(index) is not int or index not in blocks:
                    unsupported = True
            elif event_type == "message_delta":
                delta = data.get("delta")
                if not isinstance(delta, dict):
                    unsupported = True
                else:
                    stop_reason = delta.get("stop_reason")
            elif event_type == "message_stop":
                saw_message_stop = True
            else:
                unsupported = True

        if (
            unsupported or not saw_message_start or not saw_message_stop
            or stop_reason != "tool_use" or not blocks
            or sorted(blocks) != list(range(len(blocks)))
        ):
            return None
        normalized: list[dict[str, Any]] = []
        for index in range(len(blocks)):
            block = blocks[index]
            if block.get("type") == "tool_use" and input_fragments[index]:
                try:
                    tool_input = strict_json_loads("".join(input_fragments[index]))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    return None
                if not isinstance(tool_input, dict):
                    return None
                block["input"] = tool_input
            normalized.append(block)
        return _anthropic_tool_turn_from_message({"role": "assistant", "content": normalized})
