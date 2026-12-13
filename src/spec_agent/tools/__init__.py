"""Tool protocols, safe subprocess execution, and real-output replay cache."""

from .base import AsyncTool
from .canonicalize import canonicalize_pytest_output, pytest_outcome_counts
from .output_cache import ObservedOutputCache
from .subprocess import SubprocessTool, ToolExecutionError
from .workspace import (
    IsolatedToolRunner,
    ReadOnlyViolationError,
    WorkspaceIntegrityError,
    WorkspaceIntegrityGuard,
    WorkspaceSandbox,
)

__all__ = [
    "AsyncTool",
    "ObservedOutputCache",
    "IsolatedToolRunner",
    "ReadOnlyViolationError",
    "WorkspaceIntegrityError",
    "WorkspaceIntegrityGuard",
    "WorkspaceSandbox",
    "SubprocessTool",
    "ToolExecutionError",
    "canonicalize_pytest_output",
    "pytest_outcome_counts",
]
