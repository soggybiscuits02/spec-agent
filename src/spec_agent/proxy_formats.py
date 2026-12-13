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

    def tool_result_observations(self, request_body: dict[str, Any]) -> dict[str, str]: ...

    def tool_result_outputs(
        self, request_body: dict[str, Any], call_ids: tuple[str, ...]
    ) -> tuple[str, ...] | None: ...

    def candidate_batch_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        assistant_message: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        outputs: tuple[str, ...],
    ) -> dict[str, Any]: ...

    def normalized_tool_result_batch(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None: ...

    def rewrite_history_results(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        prefix_digest: str,
        contents: tuple[str, ...],
    ) -> bool: ...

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

    def tool_result_observations(self, request_body: dict[str, Any]) -> dict[str, str]:
        observations: dict[str, str] = {}
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return observations
        for message in reversed(messages):
            if not isinstance(message, dict) or message.get("role") != "tool":
                break
            if (
                isinstance(message.get("tool_call_id"), str)
                and isinstance(message.get("content"), str)
            ):
                observations[message["tool_call_id"]] = message["content"]
        return observations

    def tool_result_outputs(
        self, request_body: dict[str, Any], call_ids: tuple[str, ...]
    ) -> tuple[str, ...] | None:
        messages = request_body.get("messages")
        if not isinstance(messages, list) or len(messages) < len(call_ids):
            return None
        trailing = messages[-len(call_ids):]
        if any(
            not isinstance(message, dict) or message.get("role") != "tool"
            or message.get("tool_call_id") != call_id
            or not isinstance(message.get("content"), str)
            for message, call_id in zip(trailing, call_ids)
        ):
            return None
        return tuple(message["content"] for message in trailing)

    def candidate_batch_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        assistant_message: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        outputs: tuple[str, ...],
    ) -> dict[str, Any]:
        if len(tool_call_ids) != len(outputs):
            raise ValueError("parallel tool IDs and outputs must have equal lengths")
        body = copy.deepcopy(request_body)
        body["messages"] = copy.deepcopy(prefix) + [
            {"role": "tool", "tool_call_id": call_id, "content": output}
            for call_id, output in zip(tool_call_ids, outputs)
        ]
        return body

    def normalized_tool_result_batch(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None:
        outputs = self.tool_result_outputs(request_body, tool_call_ids)
        if outputs is None:
            return None
        body = copy.deepcopy(request_body)
        messages = body["messages"]
        for message, output in zip(messages[-len(tool_call_ids):], outputs):
            message["content"] = normalize(output)
        return body

    def rewrite_history_results(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        prefix_digest: str,
        contents: tuple[str, ...],
    ) -> bool:
        from spec_agent.proxy_turn import canonical_digest

        messages = request_body.get("messages")
        if (
            not isinstance(messages, list) or len(tool_call_ids) != len(contents)
            or len(messages) < len(tool_call_ids)
        ):
            return False
        for start in range(len(messages) - len(tool_call_ids) + 1):
            if canonical_digest(messages[:start]) != prefix_digest:
                continue
            trailing = messages[start:start + len(tool_call_ids)]
            if any(
                not isinstance(message, dict) or message.get("role") != "tool"
                or message.get("tool_call_id") != call_id
                for message, call_id in zip(trailing, tool_call_ids)
            ):
                continue
            for message, content in zip(trailing, contents):
                message["content"] = content
            return True
        return False

    def candidate_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        turn: ObservedToolTurn,
        output: str,
    ) -> dict[str, Any]:
        return self.candidate_batch_body(
            request_body, prefix, getattr(turn, "assistant_message", prefix[-1] if prefix else {}),
            (turn.tool_call_id,), (output,),
        )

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

    def tool_result_observations(self, request_body: dict[str, Any]) -> dict[str, str]:
        observations: dict[str, str] = {}
        messages = request_body.get("messages")
        if not isinstance(messages, list):
            return observations
        message = messages[-1] if messages else None
        if not isinstance(message, dict) or message.get("role") != "user":
            return observations
        for block in self._blocks(message):
            if (
                block.get("type") == "tool_result"
                and isinstance(block.get("tool_use_id"), str)
                and isinstance(block.get("content"), str)
            ):
                observations[block["tool_use_id"]] = block["content"]
        return observations

    def tool_result_outputs(
        self, request_body: dict[str, Any], call_ids: tuple[str, ...]
    ) -> tuple[str, ...] | None:
        messages = request_body.get("messages")
        if not isinstance(messages, list) or not messages:
            return None
        message = messages[-1]
        if not isinstance(message, dict) or message.get("role") != "user":
            return None
        results = [
            block for block in self._blocks(message) if block.get("type") == "tool_result"
        ]
        if len(results) != len(call_ids):
            return None
        if any(
            block.get("tool_use_id") != call_id or not isinstance(block.get("content"), str)
            for block, call_id in zip(results, call_ids)
        ):
            return None
        return tuple(block["content"] for block in results)

    def candidate_batch_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        assistant_message: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        outputs: tuple[str, ...],
    ) -> dict[str, Any]:
        if len(tool_call_ids) != len(outputs):
            raise ValueError("parallel tool IDs and outputs must have equal lengths")
        body = copy.deepcopy(request_body)
        body["messages"] = copy.deepcopy(prefix) + [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": output}
                for call_id, output in zip(tool_call_ids, outputs)
            ],
        }]
        return body

    def normalized_tool_result_batch(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        normalize: Callable[[str], str],
    ) -> dict[str, Any] | None:
        outputs = self.tool_result_outputs(request_body, tool_call_ids)
        if outputs is None:
            return None
        body = copy.deepcopy(request_body)
        results = [
            block for block in self._blocks(body["messages"][-1])
            if block.get("type") == "tool_result"
        ]
        for block, output in zip(results, outputs):
            block["content"] = normalize(output)
        return body

    def rewrite_history_results(
        self,
        request_body: dict[str, Any],
        tool_call_ids: tuple[str, ...],
        prefix_digest: str,
        contents: tuple[str, ...],
    ) -> bool:
        from spec_agent.proxy_turn import canonical_digest

        messages = request_body.get("messages")
        if not isinstance(messages, list) or len(tool_call_ids) != len(contents):
            return False
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            if canonical_digest(messages[:index]) != prefix_digest:
                continue
            results = [
                block for block in self._blocks(message) if block.get("type") == "tool_result"
            ]
            if len(results) != len(tool_call_ids) or any(
                block.get("tool_use_id") != call_id or not isinstance(block.get("content"), str)
                for block, call_id in zip(results, tool_call_ids)
            ):
                continue
            for block, content in zip(results, contents):
                block["content"] = content
            return True
        return False

    def candidate_body(
        self,
        request_body: dict[str, Any],
        prefix: list[dict[str, Any]],
        turn: ObservedToolTurn,
        output: str,
    ) -> dict[str, Any]:
        return self.candidate_batch_body(
            request_body, prefix, getattr(turn, "assistant_message", prefix[-1] if prefix else {}),
            (turn.tool_call_id,), (output,),
        )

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
