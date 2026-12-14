from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from spec_agent.models.backend_control import BackendControlPlaneError, HttpBackendLifecycleHook


@pytest.mark.parametrize("url", ["http://example.com", "https://10.0.0.1:8443"])
def test_lifecycle_hook_rejects_remote_hosts_without_allowlist(url):
    with pytest.raises(ValueError, match="not in allowed_hosts"):
        HttpBackendLifecycleHook(url)


def test_lifecycle_hook_accepts_loopback_and_exact_allowlisted_hostname():
    for host in ("127.0.0.1", "[::1]", "localhost"):
        hook = HttpBackendLifecycleHook(f"http://{host}:9000")
        assert hook.base_url.startswith("http://")

    allowed = HttpBackendLifecycleHook(
        "https://inference.example:8443/control", allowed_hosts=("inference.example",)
    )
    assert allowed.base_url == "https://inference.example:8443/control/"


def test_lifecycle_hook_rejects_url_userinfo_and_bad_allowlist_entries():
    with pytest.raises(ValueError, match="userinfo"):
        HttpBackendLifecycleHook("https://user:secret@127.0.0.1")
    with pytest.raises(ValueError, match="bare hostnames"):
        HttpBackendLifecycleHook("https://remote.example", allowed_hosts=("https://remote.example",))


def test_lifecycle_hook_rejects_allowlist_mismatch():
    with pytest.raises(ValueError, match="not in allowed_hosts"):
        HttpBackendLifecycleHook(
            "https://different.example", allowed_hosts=("inference.example",)
        )


def test_lifecycle_hook_does_not_follow_redirects():
    redirected_requests = []

    class DestinationHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            redirected_requests.append(self.path)
            self.send_response(200)
            self.end_headers()

    destination = ThreadingHTTPServer(("127.0.0.1", 0), DestinationHandler)

    class RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            self.send_response(302)
            self.send_header(
                "Location", f"http://127.0.0.1:{destination.server_port}/redirect-target"
            )
            self.end_headers()

    source = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True)
        for server in (source, destination)
    ]
    for thread in threads:
        thread.start()
    try:
        hook = HttpBackendLifecycleHook(f"http://127.0.0.1:{source.server_port}")

        async def call():
            with pytest.raises(BackendControlPlaneError):
                await hook.on_preemptive_abort("request-1")

        asyncio.run(call())
        assert redirected_requests == []
    finally:
        for server in (source, destination):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=1)
