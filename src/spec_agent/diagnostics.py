"""Offline installation and workspace diagnostics for the command-line tool."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from spec_agent import __version__
from spec_agent.workspace_state import workspace_bayesian_state_path

_DISTRIBUTION_NAME = "spec-agent-ste"
_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def collect_diagnostics(workspace: str | Path, protocol: str) -> dict[str, Any]:
    """Return checks without making network requests or exposing credential values."""
    if protocol not in _KEY_ENV:
        raise ValueError("protocol must be openai or anthropic")
    root = Path(workspace).expanduser().resolve()
    checks: list[dict[str, str]] = []

    checks.append({
        "name": "python",
        "status": "ok" if sys.version_info >= (3, 10) else "error",
        "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    })
    try:
        installed_version = importlib.metadata.version(_DISTRIBUTION_NAME)
        detail = f"{_DISTRIBUTION_NAME} {installed_version} (module {__version__})"
        status = "ok" if installed_version == __version__ else "warning"
        if status == "warning":
            detail += "; installed metadata and imported module versions differ"
    except importlib.metadata.PackageNotFoundError:
        status = "warning"
        detail = f"distribution metadata for {_DISTRIBUTION_NAME} not found; source-tree import only"
    checks.append({"name": "package", "status": status, "detail": detail})

    if root.is_dir():
        checks.append({"name": "workspace", "status": "ok", "detail": str(root)})
        try:
            state_path = workspace_bayesian_state_path(root)
            checks.append({
                "name": "state_path",
                "status": "ok",
                "detail": str(state_path),
            })
        except (OSError, ValueError) as exc:
            checks.append({"name": "state_path", "status": "error", "detail": str(exc)})
        try:
            git = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            git = None
        if git is not None and git.returncode == 0:
            detail = git.stdout.decode("utf-8", errors="replace").strip()
            checks.append({"name": "git", "status": "ok", "detail": detail})
        else:
            checks.append({
                "name": "git",
                "status": "warning",
                "detail": "workspace is not a readable Git checkout; workspace-bound prediction will abstain",
            })
    else:
        checks.append({"name": "workspace", "status": "error", "detail": f"not a directory: {root}"})

    key_name = _KEY_ENV[protocol]
    key_present = bool(os.environ.get(key_name, "").strip())
    checks.append({
        "name": "credential",
        "status": "ok" if key_present else "warning",
        "detail": f"{key_name} is configured" if key_present else (
            f"{key_name} is not set; this can be valid for an unauthenticated local endpoint"
        ),
    })
    return {
        "distribution": _DISTRIBUTION_NAME,
        "version": __version__,
        "protocol": protocol,
        "network_requests_made": False,
        "checks": checks,
    }


def run_doctor(workspace: str | Path, protocol: str, *, json_output: bool = False) -> int:
    """Print offline setup diagnostics; warnings do not imply an error."""
    report = collect_diagnostics(workspace, protocol)
    if json_output:
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    else:
        for check in report["checks"]:
            print(f"[{check['status']}] {check['name']}: {check['detail']}")
        print("No network request was made; this does not verify provider access or readiness.")
    return 1 if any(check["status"] == "error" for check in report["checks"]) else 0
