"""Run local real-pytest HTTP/SSE traces for clean-summary speculation.

This is a mechanism test with a fixed mock upstream, not live-model latency,
quality, or generalization evidence.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.proxy import OpenAIChatCompletionsProxy

CALL_ID = "call_pytest"
CALL_ARGS = '{"command":"pytest -q"}'
TOOL_CALL = (
    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
    '"id":"call_pytest","type":"function","function":{"name":"pytest",'
    '"arguments":"{\\"command\\":\\"pytest -q\\"}"}}]},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    'data: [DONE]\n\n'
).encode()


def _fixture(root: Path) -> tuple[Path, Path]:
    module, tests = root / "mathlib.py", root / "test_mathlib.py"
    module.write_text(
        "def add(a, b):\n"
        "    if (a, b) == (2, 3):\n        return a + b - 1\n"
        "    return a + b\n"
    )
    tests.write_text(
        "from mathlib import add\n\n"
        "def test_add_1():\n    assert add(0, 0) == 0\n\n"
        "def test_add_2():\n    assert add(1, 1) == 2\n\n"
        "def test_add_3():\n    assert add(2, 3) == 5\n\n"
        "def test_add_4():\n    assert add(3, 4) == 7\n\n"
        "def test_add_5():\n    assert add(-1, 1) == 0\n"
    )
    return module, tests


def _digest(*paths: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        h.update(path.name.encode()); h.update(b"\0"); h.update(path.read_bytes()); h.update(b"\0")
    return h.hexdigest()


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=root, env=env, text=True, capture_output=True, timeout=60, check=False,
    )


def _result(run: subprocess.CompletedProcess[str]) -> str:
    return f"exit_code: {run.returncode}\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"


def _messages(output: str) -> list[dict]:
    return [{"role": "tool", "tool_call_id": CALL_ID, "content": output}]


def _assistant_call() -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": CALL_ID, "type": "function",
        "function": {"name": "pytest", "arguments": CALL_ARGS},
    }]}


def _request_body(messages: list[dict]) -> dict:
    return {
        "model": "mock-target", "stream": True, "max_tokens": 64,
        "messages": messages,
        "tools": [{"type": "function", "function": {
            "name": "pytest", "parameters": {"type": "object"},
        }}],
    }


async def _post(port: int, body: dict, digest: str) -> tuple[bytes, bytes]:
    raw = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
        b"Authorization: Bearer local-demo-key\r\nContent-Type: application/json\r\n"
        + f"X-Spec-Agent-Workspace-Digest: {digest}\r\n".encode()
        + f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode() + raw
    )
    await writer.drain()
    head = bytearray()
    while (line := await reader.readline()):
        head.extend(line)
        if line in (b"\r\n", b"\n"):
            break
    body_bytes = await reader.read()
    writer.close(); await writer.wait_closed()
    return bytes(head), body_bytes


async def _read_request(reader: asyncio.StreamReader) -> dict:
    await reader.readline(); headers = {}
    while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
        key, value = line.decode().split(":", 1); headers[key.lower()] = value.strip()
    return json.loads(await reader.readexactly(int(headers["content-length"])))


async def _reply(writer: asyncio.StreamWriter, body: bytes) -> None:
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body
    )
    await writer.drain(); writer.close(); await writer.wait_closed()


def _mock_upstream(captured: list[dict], candidate: asyncio.Event):
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            payload = await _read_request(reader); captured.append(payload)
            messages = payload.get("messages", [])
            last = messages[-1] if messages else {}
            latest_user = next((m.get("content", "") for m in reversed(messages)
                                if m.get("role") == "user"), "")
            if latest_user == "summarize":
                response = b'data: {"choices":[{"delta":{"content":"Verified."}}]}\n\ndata: [DONE]\n\n'
            elif (last.get("role") == "tool" and last.get("content") ==
                  "exit_code: 0\nstdout:\n5 passed\nstderr:\n"):
                candidate.set()
                response = b'data: {"choices":[{"delta":{"content":"Verified."}}]}\n\ndata: [DONE]\n\n'
            elif last.get("role") == "tool" and "warnings summary" in last.get("content", "").lower():
                response = b'data: {"choices":[{"delta":{"content":"Warning output forwarded."}}]}\n\ndata: [DONE]\n\n'
            elif last.get("role") == "tool":
                response = b'data: {"choices":[{"delta":{"content":"Patch prepared."}}]}\n\ndata: [DONE]\n\n'
            elif latest_user == "rerun pytest":
                response = TOOL_CALL
            else:
                response = TOOL_CALL
            await _reply(writer, response)
        except (ConnectionError, asyncio.IncompleteReadError):
            writer.close(); await writer.wait_closed()
    return handler


async def _baseline() -> dict:
    """Real pytest replay/miss through a proxy with synthesis disabled."""
    with tempfile.TemporaryDirectory(prefix="spec-agent-baseline-") as temp:
        root = Path(temp); module, tests = _fixture(root)
        captured: list[dict] = []; unused = asyncio.Event()
        server = await asyncio.start_server(_mock_upstream(captured, unused), "127.0.0.1", 0)
        upstream_port = server.sockets[0].getsockname()[1]
        proxy = OpenAIChatCompletionsProxy(
            f"http://127.0.0.1:{upstream_port}/v1", port=0,
            clean_pass_summary=True, enable_counterfactual_synthesis=False,
        )
        await proxy.start()
        try:
            initial = [{"role": "user", "content": "fix bug"}]
            first_prefix = initial + [_assistant_call()]
            digest1 = _digest(module, tests)
            await _post(proxy.bound_port, _request_body(initial), digest1)
            failure = await asyncio.to_thread(_run, root)
            if failure.returncode == 0 or "1 failed, 4 passed" not in failure.stdout:
                raise RuntimeError("baseline pytest fixture did not fail as expected")
            fail_output = _result(failure)
            await _post(proxy.bound_port, _request_body(first_prefix + _messages(fail_output)), digest1)
            module.write_text("def add(a, b):\n    return a + b\n")
            digest2 = _digest(module, tests)
            history = first_prefix + _messages(fail_output) + [
                {"role": "assistant", "content": "Patch prepared."},
                {"role": "user", "content": "rerun pytest"},
            ]
            _, call_body = await _post(proxy.bound_port, _request_body(history), digest2)
            if b"tool_calls" not in call_body:
                raise RuntimeError("baseline rerun did not return a tool call")
            prefix = history + [_assistant_call()]
            passing = await asyncio.to_thread(_run, root)
            if passing.returncode != 0 or "5 passed" not in passing.stdout:
                raise RuntimeError("baseline pytest fixture did not pass after patch")
            observed = _result(passing)
            start = time.perf_counter()
            _, response = await _post(
                proxy.bound_port, _request_body(prefix + _messages(observed)), digest2
            )
            wall = time.perf_counter() - start
            forwarded = any(
                m.get("role") == "tool" and m.get("content") == observed
                for payload in captured for m in payload.get("messages", [])
            )
            stats = proxy.coordinator.summary()
            return {
                "prefetch_attempts": stats["prefetch_attempts"],
                "speculative_hits": stats["speculative_hits"],
                "full_pass_output_forwarded": forwarded,
                "client_tool_result_request_seconds": wall,
                "fallback_response": "Patch prepared." in response.decode(errors="replace"),
            }
        finally:
            await proxy.close(); server.close(); await server.wait_closed()


async def run_demo() -> dict:
    baseline = await _baseline()
    with tempfile.TemporaryDirectory(prefix="spec-agent-optin-") as temp:
        root = Path(temp); module, tests = _fixture(root)
        captured: list[dict] = []; candidate = asyncio.Event()
        server = await asyncio.start_server(_mock_upstream(captured, candidate), "127.0.0.1", 0)
        upstream_port = server.sockets[0].getsockname()[1]
        gate = AdaptiveSpeculationGate(
            expected_tool_latencies_ms={"pytest": 5000},
            prediction_latency_ms=1, continuation_latency_ms=5,
            rollback_latency_ms=5, cancellation_latency_ms=1,
            scheduling_overhead_ms=.1, verification_overhead_ms=.1,
        )
        proxy = OpenAIChatCompletionsProxy(
            f"http://127.0.0.1:{upstream_port}/v1", port=0,
            clean_pass_summary=True, enable_counterfactual_synthesis=True,
            counterfactual_transition_confidence=.8, max_speculative_branches=1,
            adaptive_gate=gate, prefetch_ready_timeout_seconds=.5,
        )
        await proxy.start()
        try:
            initial = [{"role": "user", "content": "fix bug"}]
            first_prefix = initial + [_assistant_call()]
            d1 = _digest(module, tests)
            await _post(proxy.bound_port, _request_body(initial), d1)
            failure = await asyncio.to_thread(_run, root)
            if failure.returncode == 0 or "1 failed, 4 passed" not in failure.stdout:
                raise RuntimeError("opt-in pytest fixture did not fail as expected")
            fail_output = _result(failure)
            await _post(proxy.bound_port, _request_body(first_prefix + _messages(fail_output)), d1)

            module.write_text("def add(a, b):\n    return a + b\n")
            d2 = _digest(module, tests)
            history2 = first_prefix + _messages(fail_output) + [
                {"role": "assistant", "content": "Patch prepared."},
                {"role": "user", "content": "rerun pytest"},
            ]
            _, call_body = await _post(proxy.bound_port, _request_body(history2), d2)
            if b"tool_calls" not in call_body:
                raise RuntimeError("post-patch proxy turn did not return pytest call")
            prefix2 = history2 + [_assistant_call()]
            await asyncio.wait_for(candidate.wait(), timeout=3)
            passing = await asyncio.to_thread(_run, root)
            if passing.returncode != 0 or "5 passed" not in passing.stdout:
                raise RuntimeError("opt-in pytest fixture did not pass after patch")
            pass_output = _result(passing)
            start = time.perf_counter()
            _, hit_response = await _post(
                proxy.bound_port, _request_body(prefix2 + _messages(pass_output)), d2
            )
            hit_wall = time.perf_counter() - start
            if b"Verified." not in hit_response:
                raise RuntimeError(
                    f"clean pass summary did not select prefetched candidate: {hit_response!r}; "
                    f"stats={proxy.coordinator.summary()}; pass={pass_output!r}; "
                    f"pending={[(p.predictions, p.candidates, p.branch_count) for p in proxy.coordinator._pending.values()]}"
                )

            third = prefix2 + _messages(pass_output) + [
                {"role": "assistant", "content": "Verified."},
                {"role": "user", "content": "summarize"},
            ]
            _, third_response = await _post(proxy.bound_port, _request_body(third), d2)
            if b"Verified." not in third_response:
                raise RuntimeError("third-turn history rewrite did not preserve the hit")
            t3_rewrite = proxy.coordinator.summary()["session_rewrite_hits"] > 0

            # A second fail/fix transition emits a warning on the passing run.
            module.write_text(
                "def add(a, b):\n"
                "    if (a, b) == (2, 3):\n        return a + b - 1\n"
                "    return a + b\n"
            )
            d3 = _digest(module, tests)
            regression_history = third + [{"role": "user", "content": "rerun pytest"}]
            _, regression_call = await _post(
                proxy.bound_port, _request_body(regression_history), d3
            )
            if b"tool_calls" not in regression_call:
                raise RuntimeError("second transition did not request pytest")
            prefix3 = regression_history + [_assistant_call()]
            regression = await asyncio.to_thread(_run, root)
            if regression.returncode == 0 or "1 failed, 4 passed" not in regression.stdout:
                raise RuntimeError("second failure was not observed")
            regression_output = _result(regression)
            await _post(
                proxy.bound_port, _request_body(prefix3 + _messages(regression_output)), d3
            )
            module.write_text("def add(a, b):\n    return a + b\n")
            tests.write_text(
                "import warnings\nfrom mathlib import add\n\n"
                "def test_add_1():\n    warnings.warn('intentional plugin diagnostic')\n"
                "    assert add(0, 0) == 0\n\n"
                "def test_add_2():\n    assert add(1, 1) == 2\n\n"
                "def test_add_3():\n    assert add(2, 3) == 5\n\n"
                "def test_add_4():\n    assert add(3, 4) == 7\n\n"
                "def test_add_5():\n    assert add(-1, 1) == 0\n"
            )
            d4 = _digest(module, tests)
            candidate.clear()
            warning_history = prefix3 + _messages(regression_output) + [
                {"role": "assistant", "content": "Patch prepared."},
                {"role": "user", "content": "rerun pytest"},
            ]
            _, warning_call = await _post(proxy.bound_port, _request_body(warning_history), d4)
            if b"tool_calls" not in warning_call:
                raise RuntimeError("warning transition did not request pytest")
            prefix4 = warning_history + [_assistant_call()]
            await asyncio.wait_for(candidate.wait(), timeout=3)
            warning_run = await asyncio.to_thread(_run, root)
            warning_output = _result(warning_run)
            if (warning_run.returncode or "5 passed" not in warning_run.stdout
                    or "warnings summary" not in warning_run.stdout.lower()):
                raise RuntimeError(f"pytest warning fixture invalid:\n{warning_run.stdout}\n{warning_run.stderr}")
            _, warning_response = await _post(
                proxy.bound_port, _request_body(prefix4 + _messages(warning_output)), d4
            )
            warning_forwarded = any(
                m.get("role") == "tool" and m.get("content") == warning_output
                for payload in captured for m in payload.get("messages", [])
            )
            stats = proxy.coordinator.summary()
            return {
                "baseline": baseline,
                "failure_summary": "1 failed, 4 passed",
                "synthesized_pass_summary": "5 passed",
                "observed_pass_summary": "5 passed",
                "candidate_prefetches": stats["counterfactual_predictions"],
                "verified_summary_matches": stats["counterfactual_summary_matches"],
                "speculative_hits": stats["speculative_hits"],
                "speculative_misses": stats["speculative_misses"],
                "third_turn_history_rewrite": t3_rewrite,
                "warning_exit_code": warning_run.returncode,
                "warning_was_not_canonicalized_and_was_forwarded": warning_forwarded,
                "warning_fallback_response": b"Warning output forwarded." in warning_response,
                "client_result_request_seconds": hit_wall,
                "full_failure_vs_pass_output_equal": failure.stdout == passing.stdout,
                "live_model_or_provider_ttft_measured": False,
                "limitations": [
                    "One temporary pytest project, run through baseline and opt-in local proxy traces.",
                    "Fixed mock upstream; no live-model latency, quality, or provider-cancellation evidence.",
                    "A candidate summary match verifies only the opt-in observation projection, not full-output equality.",
                ],
            }
        finally:
            await proxy.close(); server.close(); await server.wait_closed()


def markdown(report: dict) -> str:
    base = report["baseline"]
    return "\n".join([
        "# Bug-Fix Transition: Local HTTP/SSE Mechanism Demo", "",
        f"- Baseline prefetches / speculative hits: `{base['prefetch_attempts']}` / `{base['speculative_hits']}`",
        f"- Baseline full passing tool output forwarded after replay miss: `{base['full_pass_output_forwarded']}`",
        f"- Opt-in failure → synthesized/observed pass: `{report['failure_summary']}` → `{report['synthesized_pass_summary']}` / `{report['observed_pass_summary']}`",
        f"- Opt-in candidate prefetches / verified summary matches: `{report['candidate_prefetches']}` / `{report['verified_summary_matches']}`",
        f"- Opt-in speculative hits / warning misses: `{report['speculative_hits']}` / `{report['speculative_misses']}`",
        f"- Turn 3 history rewrite observed: `{report['third_turn_history_rewrite']}`",
        f"- Warning-bearing pass refused and forwarded: `{report['warning_was_not_canonicalized_and_was_forwarded']}`",
        f"- Client clean-result request wall time: `{report['client_result_request_seconds']:.6f}s` (not TTFT)",
        f"- Full failure/pass output equality: `{report['full_failure_vs_pass_output_equal']}`",
        "- Live-model/provider TTFT: **not measured**", "",
        "Single local mechanism trace only; not a hit-rate, quality, or performance claim.", "",
    ])


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = await run_demo(); print(markdown(report), end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        args.output.with_suffix(".md").write_text(markdown(report))


if __name__ == "__main__":
    asyncio.run(main())
