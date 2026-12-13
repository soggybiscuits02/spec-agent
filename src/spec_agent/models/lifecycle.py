"""Optional inference-backend lifecycle controls.

These hooks express control-plane requests; their effect on GPU scheduling or
KV state is backend-specific and must be established by that backend's own
contract and integration tests.
"""

from __future__ import annotations

from typing import Protocol


class BackendLifecycleHook(Protocol):
    async def on_fork_snapshot(self) -> str: ...

    async def on_preemptive_abort(self, request_id: str) -> None: ...

    async def on_rollback_restore(self, snapshot_id: str) -> None: ...
