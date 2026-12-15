#!/usr/bin/env python3
"""Local STE mechanism demo: real pytest, deterministic mock target, no API key.

The predictor is an exact-output replay model: it learns a successful pytest
observation from the first run and reuses it on a later identical call. This is
an upper-bound mechanism demo, not learned-model evidence or a live benchmark.
A temporary failing test forces a real miss and exercises fallback with the
failure report preserved in the forwarded request. Timings are local measurements.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from spec_agent.core.prediction import OutcomePrediction
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.tools.canonicalize import canonicalize_pytest_output

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "quickstart-local-only"


class ObservedReplayModel:
    """Tiny exact replay baseline, intentionally not a predictive world model."""

    def __init__(self):
        self.outputs: dict[str, str] = {}

    @staticmethod
    def _key(call) -> str:
        return json.dumps(
            [call.name, call.arguments, call.context_key],
            sort_keys=True,
            separators=(",", ":"),
        )

    def observe(self, call, output: str) -> None:
        self.outputs[self._key(call)] = canonicalize_pytest_output(output)

    def posterior_outcomes(self, call, top_k: int = 1) -> list[OutcomePrediction]:
        output = self.outputs.get(self._key(call))
        return [OutcomePrediction(output, 1.0)] if output is not None and top_k else []


class DemoTargetHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    forwarded_tool_outputs: list[str] = []
    lock = threading.Lock()

    def log_message(self, *_args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        messages = body.get("messages", [])
        calls = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")]
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            with self.lock:
                self.forwarded_tool_outputs.append(str(last.get("content", "")))

        # After the first run, ask for one more identical call. Once that result
        # is present, return a continuation. A later user prompt asks for a
        # third run, whose injected failing test produces a deliberate miss.
        if last.get("role") == "user" or (last.get("role") == "tool" and len(calls) < 2):
            call_id = f"quickstart-call-{len(calls) + 1}"
            chunks = [
                {
                    "id": "quickstart",
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant"},
                        "finish_reason": None,
                    }],
                },
                {
                    "id": "quickstart",
                    "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "pytest_suite", "arguments": "{}"},
                        }]},
                        "finish_reason": None,
                    }],
                },
                {
                    "id": "quickstart",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls",
                    }],
                },
            ]
        else:
            # Deliberate mock inference delay makes overlap visible; it says
            # nothing about provider scheduling or real model latency.
            time.sleep(0.30)
            chunks = [
                {
                    "id": "quickstart",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": "The test result is recorded. "
                            "STE verified or corrected this continuation.",
                        },
                        "finish_reason": None,
                    }],
                },
                {
                    "id": "quickstart",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }],
                },
            ]
        payload = b"".join(
            b"data: " + json.dumps(chunk, separators=(",", ":")).encode() + b"\n\n"
            for chunk in chunks
        ) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        # This mock serves exactly one request per connection; make socket
        # teardown explicit so threaded-server shutdown cannot await keep-alive.
        self.close_connection = True
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except BrokenPipeError:
            # Expected when the proxy cancels a losing candidate upstream.
            pass


def _send_request(port: int, messages: list[dict[str, Any]]) -> tuple[dict[str, Any], float, float]:
    body = json.dumps({
        "model": "local-quickstart",
        "messages": messages,
        "stream": True,
        "max_tokens": 128,
    }).encode()
    request = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    started = time.perf_counter()
    first_event_ms: float | None = None
    events: list[dict[str, Any]] = []
    tool_fragments: dict[int, dict[str, str]] = {}
    text: list[str] = []
    with urlopen(request, timeout=45) as response:
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            if first_event_ms is None:
                first_event_ms = (time.perf_counter() - started) * 1000
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            events.append(event)
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text.append(delta["content"])
                for fragment in delta.get("tool_calls") or []:
                    index = fragment.get("index", 0)
                    state = tool_fragments.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    state["id"] += fragment.get("id", "")
                    function = fragment.get("function") or {}
                    state["name"] += function.get("name", "")
                    state["arguments"] += function.get("arguments", "")
    elapsed_ms = (time.perf_counter() - started) * 1000
    result: dict[str, Any] = {"content": "".join(text)}
    if tool_fragments:
        state = tool_fragments[min(tool_fragments)]
        result = {
            "tool_call": {
                "id": state["id"],
                "name": state["name"],
                "arguments": json.loads(state["arguments"]),
            }
        }
    result["events"] = events
    return result, first_event_ms if first_event_ms is not None else elapsed_ms, elapsed_ms


def _run_pytest() -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_runtime.py"],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
        timeout=40,
    )
    return (
        f"exit_code: {result.returncode}\n"
        f"stdout:\n{result.stdout}"
        f"\nstderr:\n{result.stderr}"
    )


def _tool_message(call_id: str, output: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": output}


def _assistant_tool_message(call: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call["id"], "type": "function", "function": {
            "name": call["name"], "arguments": json.dumps(call["arguments"]),
        },
    }]}


async def _run_demo() -> None:
    DemoTargetHandler.forwarded_tool_outputs.clear()
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), DemoTargetHandler)
    upstream.daemon_threads = True
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    proxy = OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream.server_port}/v1",
        bayesian_model=ObservedReplayModel(),
        prefetch_ready_timeout_seconds=0.10,
        prefetch_ttl_ms=15_000,
    )
    await proxy.start()
    history: list[dict[str, Any]] = [{"role": "user", "content": "Run the designated pytest runtime smoke tests."}]
    rows: list[tuple[str, float, float]] = []
    forced_failure = ROOT / "tests" / f"test_quickstart_forced_miss_{os.getpid()}.py"
    try:
        # Cold turn: no replay exists, so the tool-call request passes through.
        response, ttft_ms, _elapsed = await asyncio.to_thread(
            _send_request, proxy.bound_port, history
        )
        call = response["tool_call"]
        tool_output = await asyncio.to_thread(_run_pytest)
        history.extend([
            _assistant_tool_message(call),
            _tool_message(call["id"], tool_output),
        ])
        print(f"Cold tool run completed; first model-request TTFT {ttft_ms:.1f} ms")

        # The next model response asks for the same tool. The proxy has learned
        # the previous real observation and can prefetch its continuation.
        response, _ttft_ms, _elapsed = await asyncio.to_thread(
            _send_request, proxy.bound_port, history
        )
        call = response["tool_call"]
        tool_output = await asyncio.to_thread(_run_pytest)
        history.extend([
            _assistant_tool_message(call),
            _tool_message(call["id"], tool_output),
        ])
        response, hit_ttft_ms, hit_step_ms = await asyncio.to_thread(
            _send_request, proxy.bound_port, history
        )
        rows.append(("warm verified follow-up", hit_ttft_ms, hit_step_ms))
        history.append({"role": "assistant", "content": response.get("content", "")})

        # Request a third identical tool call, but add a temporary failing test.
        # Pytest emits a full failure report; mismatch cancels the candidate and
        # forwards the actual observation upstream for corrective reasoning.
        history.append({"role": "user", "content": "Run the tests once more."})
        response, _ttft_ms, _elapsed = await asyncio.to_thread(_send_request, proxy.bound_port, history)
        call = response["tool_call"]
        history.append(_assistant_tool_message(call))
        forced_failure.write_text(
            "def test_quickstart_forced_miss():\n"
            "    assert False, 'quickstart forced speculative miss with traceback'\n",
            encoding="utf-8",
        )
        failed = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q",
                "tests/test_runtime.py", str(forced_failure.relative_to(ROOT)),
                "-k", "quickstart_forced_miss", "--tb=long",
            ],
            cwd=ROOT, env=os.environ.copy(),
            capture_output=True, text=True, check=False, timeout=40,
        )
        failing_output = (
            f"exit_code: {failed.returncode}\nstdout:\n{failed.stdout}"
            f"\nstderr:\n{failed.stderr}"
        )
        history.append(_tool_message(call["id"], failing_output))
        response, miss_ttft_ms, miss_step_ms = await asyncio.to_thread(
            _send_request, proxy.bound_port, history
        )
        rows.append(("forced failing-tool miss", miss_ttft_ms, miss_step_ms))
        fallback_preserved = any(
            "quickstart forced speculative miss with traceback" in output
            and "AssertionError" in output
            for output in DemoTargetHandler.forwarded_tool_outputs
        )

        summary = proxy.coordinator.summary()
        print("\nMeasured local protocol demo (mock target; real pytest tool):")
        print(f"{'case':<28} {'TTFT ms':>10} {'request ms':>12}")
        for name, ttft, elapsed in rows:
            print(f"{name:<28} {ttft:>10.1f} {elapsed:>12.1f}")
        print(
            f"Proxy counters: observed={summary['turns_observed']}, "
            f"prefetches={summary['prefetch_attempts']}, hits={summary['speculative_hits']}, "
            f"misses={summary['speculative_misses']}, aborted_branches={summary['aborted_branches']}"
        )
        print(f"Forced-miss traceback forwarded upstream intact: {'yes' if fallback_preserved else 'no'}")
        print("This replay upper bound is not live-model speedup or provider-cancellation evidence.")
    finally:
        if forced_failure.exists():
            forced_failure.unlink()
        await proxy.close()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2)


if __name__ == "__main__":
    asyncio.run(_run_demo())
