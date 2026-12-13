"""Interfaces for asynchronous environment tools."""

from __future__ import annotations

from typing import Any, Protocol

from spec_agent.core.engine import ToolCall


class AsyncTool(Protocol):
    async def __call__(self, tool_call: ToolCall) -> str: ...
