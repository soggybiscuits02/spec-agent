"""Configurable JSON/HTTP adapter for inference backend lifecycle endpoints.

The adapter deliberately does not encode assumptions about SGLang, vLLM,
llama.cpp, or proxy behavior. Configure endpoint paths and validate their
semantics against the specific server version in use.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.rstrip(".").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BackendControlPlaneError(RuntimeError):
    """Raised when a configured backend lifecycle endpoint fails or is invalid."""


class HttpBackendLifecycleHook:
    """POST lifecycle operations to a caller-configured local/control API.

    Expected generic contract:
      * snapshot endpoint accepts ``{"action":"save"}`` and returns
        ``{"snapshot_id":"..."}``;
      * abort endpoint accepts ``{"request_id":"..."}``;
      * restore endpoint accepts ``{"snapshot_id":"..."}``.

    Endpoint paths and headers are configurable. By default ``base_url`` must
    resolve syntactically to a loopback host. Remote hosts require an exact
    hostname entry in ``allowed_hosts``; redirects are disabled so the request
    cannot escape that allowlist. Prefer the exact hostname of the configured
    model endpoint rather than broad DNS suffixes. A successful HTTP response
    only proves the endpoint acknowledged the request; it does not prove that
    generation stopped, GPU resources were released, or KV state was restored.
    """

    def __init__(
        self,
        base_url: str,
        *,
        snapshot_path: str = "/control/snapshot",
        abort_path: str = "/control/abort",
        restore_path: str = "/control/restore",
        headers: Mapping[str, str] | None = None,
        allowed_hosts: Sequence[str] = (),
        timeout_seconds: float = 5.0,
        max_response_bytes: int = 1_048_576,
    ) -> None:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an absolute HTTP(S) URL without userinfo/query/fragment")
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError("base_url has an invalid port") from exc
        if not 1 <= port <= 65535:
            raise ValueError("base_url port must be between 1 and 65535")
        if isinstance(allowed_hosts, str):
            raise TypeError("allowed_hosts must be a sequence of hostnames, not a string")
        normalized_allowlist = set()
        for host in allowed_hosts:
            if not isinstance(host, str) or not host.strip() or any(char in host for char in "/@?#"):
                raise ValueError("allowed_hosts entries must be bare hostnames")
            normalized_allowlist.add(host.rstrip(".").lower())
        hostname = parsed.hostname.rstrip(".").lower()
        if not _is_loopback_host(hostname) and hostname not in normalized_allowlist:
            raise ValueError(
                f"non-loopback lifecycle host {hostname!r} is not in allowed_hosts"
            )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive")
        paths = (snapshot_path, abort_path, restore_path)
        if any(not path.startswith("/") or "?" in path or "#" in path for path in paths):
            raise ValueError("control endpoint paths must be absolute paths without query or fragment")
        self.base_url = base_url.rstrip("/") + "/"
        self.snapshot_path = snapshot_path
        self.abort_path = abort_path
        self.restore_path = restore_path
        self.headers = dict(headers or {})
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

    async def on_fork_snapshot(self) -> str:
        response = await self._post(self.snapshot_path, {"action": "save"})
        snapshot_id = response.get("snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise BackendControlPlaneError("snapshot endpoint did not return a non-empty snapshot_id")
        return snapshot_id

    async def on_preemptive_abort(self, request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        await self._post(self.abort_path, {"request_id": request_id})

    async def on_rollback_restore(self, snapshot_id: str) -> None:
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise ValueError("snapshot_id must be a non-empty string")
        await self._post(self.restore_path, {"snapshot_id": snapshot_id})

    async def _post(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self._post_sync, path, payload)

    def _post_sync(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        url = urljoin(self.base_url, path)
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        try:
            opener = build_opener(_NoRedirectHandler())
            with opener.open(request, timeout=self.timeout_seconds) as response:
                response_body = response.read(self.max_response_bytes + 1)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise BackendControlPlaneError(f"control-plane POST {path} failed: {exc}") from exc
        if len(response_body) > self.max_response_bytes:
            raise BackendControlPlaneError("control-plane response exceeded configured size limit")
        if not response_body:
            return {}
        try:
            decoded = json.loads(response_body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendControlPlaneError("control-plane endpoint returned invalid JSON") from exc
        if not isinstance(decoded, dict):
            raise BackendControlPlaneError("control-plane response must be a JSON object")
        return decoded
