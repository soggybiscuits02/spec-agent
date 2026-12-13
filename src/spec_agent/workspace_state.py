"""Workspace-isolated paths for opt-in persistent Bayesian observations."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def workspace_bayesian_state_path(
    workspace_root: str | os.PathLike[str], explicit_path: str | os.PathLike[str] | None = None
) -> Path:
    """Resolve a private state location, isolated by canonical workspace path.

    The workspace path hash chooses a stable file across Git revisions. Actual
    posterior entries remain keyed by the Git workspace fingerprint supplied to
    ``BayesianOutcomeModel``. Persistent files may contain tool arguments and
    outputs, so callers should protect and retain them accordingly.
    """
    root = Path(workspace_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("workspace root must be an existing directory")
    if explicit_path is not None:
        resolved = Path(explicit_path).expanduser().resolve()
        if resolved.is_relative_to(root):
            raise ValueError("Bayesian state file must be outside the workspace to avoid fingerprint self-reference")
        return resolved
    state_home = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")).expanduser().resolve()
    identity = hashlib.sha256(os.fsencode(str(root))).hexdigest()[:24]
    default_path = state_home / "spec-agent" / f"bayesian-{identity}.json"
    if default_path.is_relative_to(root):
        raise ValueError("XDG_STATE_HOME must resolve outside the workspace")
    return default_path
