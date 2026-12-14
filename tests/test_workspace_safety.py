from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from spec_agent.core.engine import ToolCall
from spec_agent.tools.subprocess import SubprocessTool
from spec_agent.tools.workspace import (
    IsolatedToolRunner,
    ReadOnlyViolationError,
    WorkspaceIntegrityError,
    WorkspaceSandbox,
)


def make_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Workspace Test"], check=True)
    (root / "tracked.txt").write_text("baseline\n")
    subprocess.run(["git", "-C", str(root), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "baseline"], check=True)


def test_read_only_subprocess_detects_tracked_source_mutation(tmp_path: Path):
    async def run() -> None:
        make_repo(tmp_path)
        tool = SubprocessTool(
            {"inspect": lambda _args: [
                sys.executable, "-c", "from pathlib import Path; Path('tracked.txt').write_text('changed\\n')"
            ]},
            cwd=tmp_path,
            read_only_tools=("inspect",),
        )
        with pytest.raises(ReadOnlyViolationError, match="changed Git-visible"):
            await tool(ToolCall("inspect", {}))
        assert (tmp_path / "tracked.txt").read_text() == "changed\n"

    asyncio.run(run())


def test_read_only_guard_ignores_configured_ephemeral_cache_paths(tmp_path: Path):
    async def run() -> None:
        make_repo(tmp_path)
        tool = SubprocessTool(
            {"inspect": lambda _args: [
                sys.executable, "-c",
                "from pathlib import Path; Path('.pytest_cache').mkdir(); Path('.pytest_cache/item').write_text('cache')"
            ]},
            cwd=tmp_path,
            read_only_tools=("inspect",),
        )
        assert "exit_code: 0" in await tool(ToolCall("inspect", {}))

    asyncio.run(run())


def test_read_only_guard_detects_non_ignored_untracked_artifact(tmp_path: Path):
    async def run() -> None:
        make_repo(tmp_path)
        tool = SubprocessTool(
            {"inspect": lambda _args: [
                sys.executable, "-c", "from pathlib import Path; Path('unexpected.bin').write_bytes(b'x')"
            ]},
            cwd=tmp_path,
            read_only_tools=("inspect",),
        )
        with pytest.raises(ReadOnlyViolationError):
            await tool(ToolCall("inspect", {}))
        assert (tmp_path / "unexpected.bin").read_bytes() == b"x"

    asyncio.run(run())


def test_workspace_sandbox_refuses_publish_after_source_changes(tmp_path: Path):
    make_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sandbox:
        (sandbox.path / "tracked.txt").write_text("sandbox\n")
        (tmp_path / "tracked.txt").write_text("concurrent\n")
        with pytest.raises(WorkspaceIntegrityError, match="source workspace changed"):
            sandbox.publish()
    assert (tmp_path / "tracked.txt").read_text() == "concurrent\n"


def test_workspace_sandbox_discards_by_default_and_publishes_explicitly(tmp_path: Path):
    make_repo(tmp_path)
    with WorkspaceSandbox(tmp_path) as sandbox:
        (sandbox.path / "tracked.txt").write_text("sandbox-only\n")
        (sandbox.path / "new.txt").write_text("new\n")
        assert (tmp_path / "tracked.txt").read_text() == "baseline\n"
    assert (tmp_path / "tracked.txt").read_text() == "baseline\n"
    assert not (tmp_path / "new.txt").exists()

    with WorkspaceSandbox(tmp_path) as sandbox:
        (sandbox.path / "tracked.txt").write_text("published\n")
        (sandbox.path / "new.txt").write_text("new\n")
        sandbox.publish()
    assert (tmp_path / "tracked.txt").read_text() == "published\n"
    assert (tmp_path / "new.txt").read_text() == "new\n"


def test_workspace_sandbox_rejects_absolute_or_external_symlinks(tmp_path: Path):
    make_repo(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_text("outside")
    try:
        (tmp_path / "external-link").symlink_to(outside)
        with pytest.raises(WorkspaceIntegrityError, match="unsafe symlink"):
            with WorkspaceSandbox(tmp_path):
                pass
    finally:
        outside.unlink(missing_ok=True)


def test_isolated_runner_discards_unless_successful_tool_is_allowlisted(tmp_path: Path):
    async def run() -> None:
        make_repo(tmp_path)
        builder = lambda _args: [
            sys.executable,
            "-c",
            "from pathlib import Path; Path('tracked.txt').write_text('from sandbox\\n')",
        ]
        discard = IsolatedToolRunner({"write": builder}, cwd=tmp_path)
        await discard(ToolCall("write", {}))
        assert (tmp_path / "tracked.txt").read_text() == "baseline\n"

        publish = IsolatedToolRunner(
            {"write": builder}, cwd=tmp_path, publish_on_success=("write",)
        )
        await publish(ToolCall("write", {}))
        assert (tmp_path / "tracked.txt").read_text() == "from sandbox\n"

    asyncio.run(run())


def test_isolated_runner_read_only_tool_uses_zero_copy_integrity_checked_path(
    tmp_path: Path, monkeypatch
):
    async def run() -> None:
        make_repo(tmp_path)

        def no_copy(_self):
            raise AssertionError("read-only fast path must not create a workspace copy")

        monkeypatch.setattr(WorkspaceSandbox, "__enter__", no_copy)
        runner = IsolatedToolRunner(
            {"inspect": lambda _args: [sys.executable, "-c", "print('read-only')"]},
            cwd=tmp_path,
            read_only_tools=("inspect",),
        )
        assert "exit_code: 0" in await runner(ToolCall("inspect", {}))
        assert "inspect" in runner.early_dispatch_safe_tools

    asyncio.run(run())
