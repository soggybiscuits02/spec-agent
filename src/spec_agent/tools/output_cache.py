"""An exact-match world-model baseline backed by prior real observations.

This is useful for replay evaluation and cache upper bounds. It is not a
predictive language model and should never be reported as one.
"""

from __future__ import annotations

import json
from typing import Any

from spec_agent.core.engine import History, ToolCall


class ObservedOutputCache:
    def __init__(self) -> None:
        self._outputs: dict[str, str] = {}

    @staticmethod
    def key(call: ToolCall) -> str:
        return json.dumps(
            {"name": call.name, "arguments": call.arguments},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def observe(self, call: ToolCall, output: str) -> None:
        self._outputs[self.key(call)] = output

    async def __call__(self, call: ToolCall, history: History) -> str:
        try:
            return self._outputs[self.key(call)]
        except KeyError as exc:
            raise LookupError(f"no prior real observation for tool {call.name!r}") from exc
