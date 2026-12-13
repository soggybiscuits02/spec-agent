"""Adapters for OpenAI-compatible asynchronous chat-completion clients.

Works with the ``AsyncOpenAI`` client from ``openai`` and with compatible local
vLLM servers. The provider remains optional; install ``spec-agent[openai]``.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from spec_agent.core.engine import History, ToolCall


def _usage_snapshot(response: Any, model: str) -> dict[str, Any] | None:
    """Extract optional provider token/cache counters without assuming support."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    def value(obj: Any, key: str) -> Any:
        return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)

    result: dict[str, Any] = {"model": model}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = value(usage, field)
        if count is not None:
            result[field] = count
    details = value(usage, "prompt_tokens_details")
    cached = value(details, "cached_tokens") if details is not None else None
    if cached is None:
        cached = value(usage, "cached_tokens")
    if cached is not None:
        result["cached_prompt_tokens"] = cached
    return result


class OpenAICompatibleTarget:
    """Translate the runtime's compact transcript into chat completions.

    Tool calls are requested through the standard function-calling interface.
    Assistant continuation text is returned as ``{"content": ...}``.
    """

    def __init__(self, client: Any, model: str, *, temperature: float = 0.0) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.usage_records: list[dict[str, Any]] = []

    async def __call__(self, history: History) -> Mapping[str, Any]:
        messages = self._messages(history)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[{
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
            tool_choice="none" if history and history[-1].get("role") == "tool" else "required",
            temperature=self.temperature,
        )
        usage = _usage_snapshot(response, self.model)
        if usage is not None:
            self.usage_records.append(usage)
        message = response.choices[0].message
        calls = getattr(message, "tool_calls", None)
        if calls:
            try:
                payload = json.loads(calls[0].function.arguments)
                return {"tool": payload["name"], "args": payload.get("arguments", {})}
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError("model returned an invalid agent_tool payload") from exc
        return {"content": message.content or ""}

    @staticmethod
    def _messages(history: History) -> list[dict[str, Any]]:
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
                            "name": "agent_tool",
                            "arguments": json.dumps({"name": call["name"], "arguments": call["arguments"]}),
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

    def __init__(self, client: Any, model: str, *, temperature: float = 0.0) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.usage_records: list[dict[str, Any]] = []

    async def __call__(self, tool_call: ToolCall, history: History) -> str:
        request = {
            "tool": tool_call.name,
            "arguments": tool_call.arguments,
            "history": history,
        }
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
        usage = _usage_snapshot(response, self.model)
        if usage is not None:
            self.usage_records.append(usage)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("world model returned no text prediction")
        return content
