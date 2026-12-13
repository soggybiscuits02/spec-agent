"""Structural interfaces used by the runtime."""

from __future__ import annotations

from typing import Any, Mapping, Protocol

from spec_agent.core.engine import History, ToolCall


class AsyncTargetModel(Protocol):
    async def __call__(self, history: History) -> Mapping[str, Any]: ...


class AsyncWorldModel(Protocol):
    async def __call__(self, tool_call: ToolCall, history: History) -> str: ...
