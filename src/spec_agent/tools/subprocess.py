"""Guarded async subprocess execution for explicitly registered tools.

Commands are built by trusted Python callbacks. The model can select a
registered tool and provide its arguments, but cannot submit a shell string.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spec_agent.core.engine import ToolCall

CommandBuilder = Callable[[dict[str, Any]], Sequence[str]]


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float

    def as_tool_output(self) -> str:
        return (
            f"exit_code: {self.returncode}\n"
            f"stdout:\n{self.stdout}"
            f"\nstderr:\n{self.stderr}"
        )


class ToolExecutionError(RuntimeError):
    """Raised when a registered subprocess cannot be started or times out."""


class SubprocessTool:
    """Execute only commands produced by explicitly registered builders.

    No shell is invoked. Each builder is trusted application code and should
    validate its arguments and construct a fixed, safe argv vector.
    """

    def __init__(
        self,
        command_builders: Mapping[str, CommandBuilder],
        *,
        cwd: str | Path,
        timeout_seconds: float = 30.0,
        max_output_bytes: int = 1_000_000,
    ) -> None:
        if timeout_seconds <= 0 or max_output_bytes <= 0:
            raise ValueError("timeout and output limit must be positive")
        self.command_builders = dict(command_builders)
        self.cwd = Path(cwd).resolve()
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes

    async def __call__(self, tool_call: ToolCall) -> str:
        try:
            builder = self.command_builders[tool_call.name]
        except KeyError as exc:
            raise ValueError(f"unregistered tool: {tool_call.name}") from exc
        argv = tuple(builder(dict(tool_call.arguments)))
        if not argv or any(not isinstance(part, str) or not part for part in argv):
            raise ValueError(f"builder for {tool_call.name!r} must return non-empty string argv")

        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise ToolExecutionError(f"could not start {argv[0]!r}: {exc}") from exc

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=self.timeout_seconds
            )
        except asyncio.TimeoutError as exc:
            process.kill()
            stdout_bytes, stderr_bytes = await process.communicate()
            raise ToolExecutionError(
                f"command timed out after {self.timeout_seconds:g}s: {argv!r}"
            ) from exc

        stdout = self._decode_bounded(stdout_bytes)
        stderr = self._decode_bounded(stderr_bytes)
        result = CommandResult(
            argv=argv,
            returncode=process.returncode or 0,
            stdout=stdout,
            stderr=stderr,
            elapsed_seconds=loop.time() - started,
        )
        return result.as_tool_output()

    def _decode_bounded(self, value: bytes) -> str:
        truncated = len(value) > self.max_output_bytes
        text = value[: self.max_output_bytes].decode("utf-8", errors="replace")
        if truncated:
            text += f"\n...[truncated after {self.max_output_bytes} bytes]"
        return text
