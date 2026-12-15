"""Build and install the wheel in a clean venv, then smoke-test its CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="spec-agent-wheel-") as temporary:
        temp = Path(temporary)
        wheelhouse = temp / "wheelhouse"
        wheelhouse.mkdir()
        run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(wheelhouse), str(ROOT)])
        wheels = list(wheelhouse.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one wheel, got {len(wheels)}")

        environment = temp / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        scripts = environment / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        executable = scripts / ("spec-agent.exe" if os.name == "nt" else "spec-agent")
        run([str(python), "-m", "pip", "install", "--no-deps", str(wheels[0])])
        run([str(executable), "--help"])
        doctor = run([str(executable), "doctor", "--workspace", str(temp), "--json"])
        report = json.loads(doctor.stdout)
        if report["distribution"] != "spec-agent-ste" or report["network_requests_made"] is not False:
            raise RuntimeError(f"unexpected installed CLI doctor output: {report!r}")
    print("Wheel build, clean-environment install, CLI entry point, and offline doctor passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
