"""Guarded async subprocess execution for explicitly registered tools.

Commands are built by trusted Python callbacks. The model can select a
registered tool and provide its arguments, but cannot submit a shell string.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spec_agent.core.engine import ToolCall
from spec_agent.tools.workspace import WorkspaceIntegrityGuard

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
    validate its arguments and construct a fixed, safe argv vector. Tools
    listed in ``read_only_tools`` receive a before/after Git-visible workspace
    integrity check; this is detection, not OS-level write prevention.
    """

    def __init__(
        self,
        command_builders: Mapping[str, CommandBuilder],
        *,
        cwd: str | Path,
        timeout_seconds: float = 30.0,
        max_output_bytes: int = 1_000_000,
        read_only_tools: Sequence[str] = (),
        integrity_guard: WorkspaceIntegrityGuard | None = None,
    ) -> None:
        if timeout_seconds <= 0 or max_output_bytes <= 0:
            raise ValueError("timeout and output limit must be positive")
        self.command_builders = dict(command_builders)
        self.cwd = Path(cwd).resolve()
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.read_only_tools = frozenset(read_only_tools)
        self.early_dispatch_safe_tools = self.read_only_tools
        unknown = self.read_only_tools - self.command_builders.keys()
        if unknown:
            raise ValueError(f"read_only_tools includes unknown tools: {sorted(unknown)}")
        self.integrity_guard = integrity_guard or WorkspaceIntegrityGuard(self.cwd)
        if self.integrity_guard.root != self.cwd:
            raise ValueError("integrity guard root must match subprocess cwd")

    async def __call__(self, tool_call: ToolCall) -> str:
        try:
            builder = self.command_builders[tool_call.name]
        except KeyError as exc:
            raise ValueError(f"unregistered tool: {tool_call.name}") from exc
        argv = tuple(builder(dict(tool_call.arguments)))
        if not argv or any(not isinstance(part, str) or not part for part in argv):
            raise ValueError(f"builder for {tool_call.name!r} must return non-empty string argv")

        before = self.integrity_guard.fingerprint() if tool_call.name in self.read_only_tools else None
        try:
            return await self._execute(argv)
        finally:
            if before is not None:
                self.integrity_guard.verify_unchanged(before)

    async def _execute(self, argv: tuple[str, ...]) -> str:
        loop = asyncio.get_running_loop()
        started = loop.time()
        creation_options: dict[str, Any] = {}
        if os.name == "posix":
            creation_options["start_new_session"] = True
        elif os.name == "nt":
            creation_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **creation_options,
            )
        except OSError as exc:
            raise ToolExecutionError(f"could not start {argv[0]!r}: {exc}") from exc

        assert process.stdout is not None and process.stderr is not None
        stdout_task = asyncio.create_task(self._capture_limited(process.stdout))
        stderr_task = asyncio.create_task(self._capture_limited(process.stderr))
        wait_task = asyncio.create_task(process.wait())
        completion = asyncio.gather(wait_task, stdout_task, stderr_task)
        try:
            _, stdout_capture, stderr_capture = await asyncio.wait_for(
                completion, timeout=self.timeout_seconds
            )
        except asyncio.TimeoutError as exc:
            await self._kill_process_tree(process)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            await process.wait()
            raise ToolExecutionError(
                f"command timed out after {self.timeout_seconds:g}s: {argv!r}"
            ) from exc
        except asyncio.CancelledError:
            await self._kill_process_tree(process)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            await process.wait()
            raise

        stdout = self._format_capture(*stdout_capture)
        stderr = self._format_capture(*stderr_capture)
        result = CommandResult(
            argv=argv,
            returncode=-1 if process.returncode is None else process.returncode,
            stdout=stdout,
            stderr=stderr,
            elapsed_seconds=loop.time() - started,
        )
        return result.as_tool_output()

    async def _capture_limited(
        self, stream: asyncio.StreamReader
    ) -> tuple[bytes, bool]:
        """Drain a pipe fully while retaining no more than the configured cap."""
        retained = bytearray()
        truncated = False
        while chunk := await stream.read(64 * 1024):
            remaining = self.max_output_bytes - len(retained)
            if remaining > 0:
                retained.extend(chunk[:remaining])
            if len(chunk) > max(remaining, 0):
                truncated = True
        return bytes(retained), truncated

    def _format_capture(self, value: bytes, truncated: bool) -> str:
        text = value.decode("utf-8", errors="replace")
        if truncated:
            text += f"\n...[truncated after {self.max_output_bytes} bytes]"
        return text

    @staticmethod
    async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        if os.name == "nt":
            # CREATE_NEW_PROCESS_GROUP alone does not provide a recursive kill.
            # taskkill /T targets descendants; never interpolate user text here.
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/PID", str(process.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=5.0)
            except (OSError, asyncio.TimeoutError):
                if process.returncode is None:
                    process.kill()
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            if process.returncode is None:
                process.kill()
