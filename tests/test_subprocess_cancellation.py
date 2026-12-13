from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

from spec_agent.core.engine import ToolCall
from spec_agent.tools.subprocess import SubprocessTool


@pytest.mark.skipif(os.name != "posix", reason="process-group teardown test requires POSIX")
def test_cancelling_subprocess_tool_kills_child_process_group(tmp_path: Path):
    async def run() -> None:
        spawned = tmp_path / "spawned.pid"
        delayed_marker = tmp_path / "child-survived"
        script = (
            "import pathlib, subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', "
            "'import pathlib,sys,time; time.sleep(0.5); pathlib.Path(sys.argv[1]).write_text(\"late\")', "
            f"'{delayed_marker}']); "
            f"pathlib.Path('{spawned}').write_text('started'); "
            "time.sleep(10)"
        )
        tool = SubprocessTool(
            {"long": lambda _args: [sys.executable, "-c", script]},
            cwd=tmp_path,
        )
        task = asyncio.create_task(tool(ToolCall("long", {})))
        for _ in range(100):
            if spawned.exists():
                break
            await asyncio.sleep(0.01)
        assert spawned.exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.65)
        assert not delayed_marker.exists()

    asyncio.run(run())
