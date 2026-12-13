"""Protocol-specific request/turn shapes for the experimental proxy lanes."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, Protocol

from spec_agent.proxy_turn import (
    AnthropicMessagesResponseObserver,
    ChatCompletionResponseObserver,
    ObservedToolTurn,
)


class WireFormatAdapter(Protocol):
    """Small protocol surface used by shared turn-ahead coordination."""

    name: str

    def observer(self, *, stream_requested: bool): ...

    def referenced_tool_call_ids(self, request_body: dict[str, Any]) -> list[str]: ...

    def tool_result_content(self, request_body: dict[str, Any], call_id: str) -> str | None: ...

    def candidate_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        turn: ObservedToolTurn,
        output: str,
    ) -> dict[str, Any]: ...

    def normalized_tool_result_request(
        self,
        request_body: dict[str, Any],
        call_id: str,
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None: ...

    def rewrite_history_result(
        self,
        request_body: dict[str, Any],
        call_id: str,
        prefix_digest: str,
        content: str,
    ) -> bool: ...


class OpenAIChatFormat:
    name = "openai"

    def observer(self, *, stream_requested: bool):
        return ChatCompletionResponseObserver(stream_requested=stream_requested)

    def referenced_tool_call_ids(self, request_body: dict[str, Any]) -> list[str]:
        result: list[str] = []
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return result
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
                result.append(message["tool_call_id"])
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if isinstance(calls, list):
                result.extend(
                    item["id"] for item in calls
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                )
        return result

    def tool_result_content(self, request_body: dict[str, Any], call_id: str) -> str | None:
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return None
        matches = [
            message for message in messages
            if isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
        ]
        if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
            return None
        return matches[0]["content"]

    def candidate_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        turn: ObservedToolTurn,
        output: str,
    ) -> dict[str, Any]:
        body = copy.deepcopy(request_body)
        body["messages"] = copy.deepcopy(prefix) + [{
            "role": "tool",
            "tool_call_id": turn.tool_call_id,
            "content": output,
        }]
        return body

    def normalized_tool_result_request(
        self,
        request_body: dict[str, Any],
        call_id: str,
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None:
        body = copy.deepcopy(request_body)
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        matches = [
            message for message in messages
            if isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
        ]
        if len(matches) != 1 or not isinstance(matches[0].get("content"), str):
            return None
        matches[0]["content"] = normalize(matches[0]["content"])
        return body

    def rewrite_history_result(
        self,
        request_body: dict[str, Any],
        call_id: str,
        prefix_digest: str,
        content: str,
    ) -> bool:
        from spec_agent.proxy_turn import canonical_digest

        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return False
        for index, message in enumerate(messages):
            if (
                isinstance(message, dict)
                and message.get("role") == "tool"
                and message.get("tool_call_id") == call_id
                and canonical_digest(messages[:index]) == prefix_digest
            ):
                message["content"] = content
                return True
        return False


class AnthropicMessagesFormat:
    name = "anthropic"

    def observer(self, *, stream_requested: bool):
        return AnthropicMessagesResponseObserver(stream_requested=stream_requested)

    @staticmethod
    def _blocks(message: Any) -> list[dict[str, Any]]:
        content = message.get("content") if isinstance(message, dict) else None
        return content if isinstance(content, list) and all(isinstance(item, dict) for item in content) else []

    def referenced_tool_call_ids(self, request_body: dict[str, Any]) -> list[str]:
        result: list[str] = []
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return result
        for message in messages:
            if not isinstance(message, dict):
                continue
            for block in self._blocks(message):
                if message.get("role") == "assistant" and block.get("type") == "tool_use":
                    value = block.get("id")
                elif message.get("role") == "user" and block.get("type") == "tool_result":
                    value = block.get("tool_use_id")
                else:
                    continue
                if isinstance(value, str):
                    result.append(value)
        return result

    def tool_result_content(self, request_body: dict[str, Any], call_id: str) -> str | None:
        matches: list[Any] = []
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return None
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            for block in self._blocks(message):
                if block.get("type") == "tool_result" and block.get("tool_use_id") == call_id:
                    matches.append(block.get("content"))
        if len(matches) != 1 or not isinstance(matches[0], str):
            return None
        return matches[0]

    def candidate_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        turn: ObservedToolTurn,
        output: str,
    ) -> dict[str, Any]:
        body = copy.deepcopy(request_body)
        body["messages"] = copy.deepcopy(prefix) + [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": turn.tool_call_id,
                "content": output,
            }],
        }]
        return body

    def normalized_tool_result_request(
        self,
        request_body: dict[str, Any],
        call_id: str,
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None:
        body = copy.deepcopy(request_body)
        found = 0
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            for block in self._blocks(message):
                if block.get("type") == "tool_result" and block.get("tool_use_id") == call_id:
                    if not isinstance(block.get("content"), str):
                        return None
                    found += 1
                    block["content"] = normalize(block["content"])
        return body if found == 1 else None

    def rewrite_history_result(
        self,
        request_body: dict[str, Any],
        call_id: str,
        prefix_digest: str,
        content: str,
    ) -> bool:
        from spec_agent.proxy_turn import canonical_digest

        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return False
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            prefix = canonical_digest(messages[:index])
            if prefix != prefix_digest:
                continue
            for block in self._blocks(message):
                if block.get("type") == "tool_result" and block.get("tool_use_id") == call_id:
                    if isinstance(block.get("content"), str):
                        block["content"] = content
                        return True
        return False


OPENAI_FORMAT = OpenAIChatFormat()
ANTHROPIC_FORMAT = AnthropicMessagesFormat()
FORMATS_BY_PATH = {
    "/chat/completions": OPENAI_FORMAT,
    "/messages": ANTHROPIC_FORMAT,
}
