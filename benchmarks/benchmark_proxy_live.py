#!/usr/bin/env python3
"""Opt-in live comparison for the turn-ahead proxy.

Example:
  OPENAI_API_KEY=... python benchmarks/benchmark_proxy_live.py \
      --endpoint https://api.openai.com/v1 --protocol openai --steps 5 --mode both

This tool is never invoked by the unit-test suite. It executes only the exact
read-only local commands listed in ALLOWED_COMMANDS, without a shell.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit


_FIND_COMMAND = ("find", ".", "-maxdepth", "2", "-type", "f")
if os.name == "nt":
    _FIND_COMMAND = (
        sys.executable,
        "-c",
        "from pathlib import Path; root=Path('.'); "
        "print('\\n'.join(str(p) for p in root.iterdir() if p.is_file()) + '\\n' + "
        "'\\n'.join(str(p) for d in root.iterdir() if d.is_dir() for p in d.iterdir() if p.is_file()))",
    )

ALLOWED_COMMANDS: dict[str, tuple[str, ...]] = {
    "git status": ("git", "status", "--short"),
    "find": _FIND_COMMAND,
    "pytest -q": (sys.executable, "-m", "pytest", "-q"),
}
TOOL_NAME = "run_readonly"
SYSTEM_PROMPT = (
    "Use the run_readonly tool exactly once with one of the allowed commands: "
    "git status, find, pytest -q. Do not use any other command."
)


@dataclass
class Metrics:
    round_trip_ms: list[float]
    next_turn_ttft_ms: list[float]
    hit_next_turn_ttft_ms: list[float]
    miss_next_turn_ttft_ms: list[float]
    tool_turns: int = 0
    content_turns: int = 0

    def summary(self) -> dict[str, Any]:
        def stats(values: list[float]) -> dict[str, Any]:
            ordered = sorted(values)
            return {
                "count": len(ordered),
                "mean_ms": sum(ordered) / len(ordered) if ordered else None,
                "median_ms": ordered[len(ordered) // 2] if ordered else None,
                "min_ms": ordered[0] if ordered else None,
                "max_ms": ordered[-1] if ordered else None,
                "samples_ms": list(values),
            }
        return {
            "round_trip_latency": stats(self.round_trip_ms),
            "next_turn_client_ttft": stats(self.next_turn_ttft_ms),
            "verified_hit_next_turn_ttft": stats(self.hit_next_turn_ttft_ms),
            "miss_next_turn_ttft": stats(self.miss_next_turn_ttft_ms),
            "tool_turns": self.tool_turns,
            "content_turns": self.content_turns,
        }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _proof_metrics(results: dict[str, Any]) -> dict[str, Any]:
    """Compute descriptive latency ratios when both live traces provide samples.

    No hidden-branch token telemetry currently exists, so token overhead stays
    null instead of being inferred from only the caller-visible stream.
    """
    passthrough = results.get("passthrough", {})
    speculative = results.get("speculative", {})
    if "error" in passthrough or "error" in speculative:
        return {
            "hit_ttft_ms": None,
            "step_speedup_p50": None,
            "step_speedup_mean": None,
            "hit_only_step_speedup": None,
            "miss_tax_pct": None,
            "token_overhead_ratio": None,
            "unavailable_reason": "both passthrough and speculative traces are required",
        }

    base = passthrough.get("next_turn_client_ttft", {})
    spec = speculative.get("next_turn_client_ttft", {})
    base_mean = base.get("mean_ms")
    base_median = base.get("median_ms")
    spec_mean = spec.get("mean_ms")
    spec_median = spec.get("median_ms")
    hit_mean = speculative.get("verified_hit_next_turn_ttft", {}).get("mean_ms")
    miss_mean = speculative.get("miss_next_turn_ttft", {}).get("mean_ms")
    miss_tax = (
        ((miss_mean - base_mean) / base_mean) * 100
        if miss_mean is not None and base_mean is not None and base_mean > 0
        else None
    )
    return {
        "hit_ttft_ms": hit_mean,
        "step_speedup_p50": _ratio(base_median, spec_median),
        "step_speedup_mean": _ratio(base_mean, spec_mean),
        "hit_only_step_speedup": _ratio(base_mean, hit_mean),
        "miss_tax_pct": miss_tax,
        "token_overhead_ratio": None,
        "latency_basis": (
            "unpaired descriptive means/medians from caller-visible next-turn TTFT samples; "
            "not paired or causal"
        ),
        "hit_only_step_speedup_basis": (
            "passthrough next-turn mean divided by verified-hit next-turn mean"
        ),
        "token_overhead_unavailable_reason": (
            "the proxy does not expose complete provider usage for all speculative branches, "
            "including canceled/losing branches"
        ),
    }


def _endpoint(value: str) -> tuple[str, str]:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise argparse.ArgumentTypeError("--endpoint must be an explicit http(s) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise argparse.ArgumentTypeError("endpoint must not contain credentials, query, or fragment")
    return value.rstrip("/"), parsed.path.rstrip("/")


def _run_readonly(command: str) -> str:
    argv = ALLOWED_COMMANDS.get(command)
    if argv is None:
        raise ValueError(f"command is not allowlisted: {command!r}")
    completed = subprocess.run(
        argv, cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=180, check=False, text=True,
        encoding="utf-8", errors="replace", shell=False,
    )
    output = completed.stdout[:16_000]
    return json.dumps({"exit_code": completed.returncode, "output": output}, separators=(",", ":"))


def _api_request(url: str, headers: dict[str, str], body: dict[str, Any]):
    data = json.dumps(body, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    return urllib.request.urlopen(request, timeout=180)


def _sse_json_events(response, request_started: float):
    first_content_ms: float | None = None
    events: list[dict[str, Any]] = []
    pending_event = ""
    while True:
        raw = response.readline()
        if not raw:
            break
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("event:"):
            pending_event = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                if pending_event:
                    payload.setdefault("type", pending_event)
                events.append(payload)
                if first_content_ms is None and _has_content_or_tool(payload):
                    first_content_ms = (time.perf_counter() - request_started) * 1000
            pending_event = ""
    return events, first_content_ms


def _has_content_or_tool(event: dict[str, Any]) -> bool:
    choices = event.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
            if isinstance(delta, dict) and (delta.get("content") or delta.get("tool_calls")):
                return True
    if event.get("type") == "content_block_start":
        block = event.get("content_block", {})
        return isinstance(block, dict) and block.get("type") in {"text", "tool_use"}
    return event.get("type") in {"content_block_delta", "message_start"} and bool(event.get("delta"))


def _openai_extract(
    events: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], str, str | None]:
    content = ""
    content_seen = False
    calls: dict[int, dict[str, Any]] = {}
    for event in events:
        choices = event.get("choices", [])
        for choice in choices if isinstance(choices, list) else []:
            delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
            if not isinstance(delta, dict):
                continue
            fragment = delta.get("content")
            if isinstance(fragment, str):
                content += fragment
                content_seen = True
            for item in delta.get("tool_calls", []):
                if not isinstance(item, dict):
                    continue
                index = item.get("index", 0)
                call = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                call["id"] += item.get("id") or ""
                function = item.get("function", {})
                if isinstance(function, dict):
                    call["name"] += function.get("name") or ""
                    call["arguments"] += function.get("arguments") or ""
    normalized = []
    for _, call in sorted(calls.items()):
        raw_arguments = call["arguments"] or "{}"
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments = {}
        normalized.append({
            "id": call["id"],
            "name": call["name"],
            "arguments": arguments,
            # Echo the exact streamed argument bytes back on the next turn so
            # exact prefix matching can succeed against real providers.
            "arguments_raw": raw_arguments,
        })
    return content, normalized, "openai", (content if content_seen else None)


def _anthropic_extract(
    events: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], str, str | None]:
    content = ""
    calls: dict[int, dict[str, Any]] = {}
    for event in events:
        kind = event.get("type")
        index = event.get("index")
        if kind == "content_block_start" and isinstance(index, int):
            block = event.get("content_block", {})
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls[index] = {"id": block.get("id", ""), "name": block.get("name", ""),
                                "arguments": block.get("input", {})}
            elif isinstance(block, dict) and block.get("type") == "text":
                content += block.get("text", "")
        elif kind == "content_block_delta" and isinstance(index, int):
            delta = event.get("delta", {})
            if isinstance(delta, dict) and delta.get("type") == "text_delta":
                content += delta.get("text", "")
            elif isinstance(delta, dict) and delta.get("type") == "input_json_delta" and index in calls:
                calls[index].setdefault("_partial", "")
                calls[index]["_partial"] += delta.get("partial_json", "")
    normalized = []
    for _, call in sorted(calls.items()):
        if call.pop("_partial", ""):
            try:
                call["arguments"] = json.loads(call["_partial"])
            except json.JSONDecodeError:
                call["arguments"] = {}
        normalized.append(call)
    return content, normalized, "anthropic", None


def _tool_schema(protocol: str) -> list[dict[str, Any]]:
    parameter = {"type": "object", "properties": {"command": {
        "type": "string", "enum": list(ALLOWED_COMMANDS),
    }}, "required": ["command"], "additionalProperties": False}
    if protocol == "openai":
        return [{"type": "function", "function": {
            "name": TOOL_NAME, "description": "Execute one allowlisted read-only command",
            "parameters": parameter,
        }}]
    return [{"name": TOOL_NAME, "description": "Execute one allowlisted read-only command",
             "input_schema": parameter}]


def _initial_body(protocol: str, model: str) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "stream": True, "max_tokens": 256}
    if protocol == "openai":
        body.update({"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": "Run the requested safe inspection."}],
                     "tools": _tool_schema(protocol), "tool_choice": "required"})
    else:
        body.update({"system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": "Run the requested safe inspection."}],
                     "tools": _tool_schema(protocol), "tool_choice": {"type": "tool", "name": TOOL_NAME}})
    return body


def _turn_url(endpoint: str, protocol: str) -> str:
    path = "/chat/completions" if protocol == "openai" else "/messages"
    return endpoint + path


def _request_turn(endpoint: str, protocol: str, headers: dict[str, str], body: dict[str, Any]):
    started = time.perf_counter()
    response = _api_request(_turn_url(endpoint, protocol), headers, body)
    events, ttft = _sse_json_events(response, started)
    response.close()
    elapsed = (time.perf_counter() - started) * 1000
    content, calls, _, assistant_content = (
        _openai_extract(events) if protocol == "openai" else _anthropic_extract(events)
    )
    return content, calls, elapsed, ttft, assistant_content


def _append_tool_results(
    protocol: str,
    body: dict[str, Any],
    assistant_content: str | None,
    calls: list[dict[str, Any]],
    outputs: list[str],
) -> None:
    if protocol == "openai":
        body["messages"].append({"role": "assistant", "content": assistant_content, "tool_calls": [
            {"id": call["id"], "type": "function", "function": {
                "name": call["name"],
                "arguments": call.get("arguments_raw")
                or json.dumps(call["arguments"], separators=(",", ":")),
            }} for call in calls
        ]})
        body["messages"].extend({"role": "tool", "tool_call_id": call["id"], "content": output}
                                for call, output in zip(calls, outputs))
    else:
        body["messages"].append({"role": "assistant", "content": [
            {"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["arguments"]}
            for call in calls
        ]})
        body["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": output}
            for call, output in zip(calls, outputs)
        ]})


def _run_trial(
    endpoint: str,
    protocol: str,
    model: str,
    headers: dict[str, str],
    steps: int,
    diagnostics: Callable[[], dict[str, Any]] | None = None,
) -> tuple[Metrics, dict[str, Any] | None]:
    metrics = Metrics([], [], [], [])
    for _ in range(steps):
        body = _initial_body(protocol, model)
        content, calls, elapsed, ttft, assistant_content = _request_turn(
            endpoint, protocol, headers, body
        )
        metrics.round_trip_ms.append(elapsed)
        metrics.content_turns += bool(content)
        if not calls:
            if ttft is not None:
                metrics.next_turn_ttft_ms.append(ttft)
            continue
        metrics.tool_turns += 1
        outputs = []
        for call in calls:
            if call["name"] != TOOL_NAME or not isinstance(call["arguments"], dict):
                outputs.append('{"exit_code":126,"output":"rejected unsupported tool call"}')
                continue
            command = call["arguments"].get("command")
            outputs.append(_run_readonly(command) if command in ALLOWED_COMMANDS else
                           '{"exit_code":126,"output":"rejected command outside allowlist"}')
        _append_tool_results(protocol, body, assistant_content, calls, outputs)
        before = diagnostics() if diagnostics is not None else None
        content, next_calls, elapsed, ttft, _ = _request_turn(
            endpoint, protocol, headers, body
        )
        after = diagnostics() if diagnostics is not None else None
        metrics.round_trip_ms.append(elapsed)
        metrics.content_turns += bool(content)
        if ttft is not None:
            metrics.next_turn_ttft_ms.append(ttft)
            if before is not None and after is not None:
                if after.get("hits", 0) > before.get("hits", 0):
                    metrics.hit_next_turn_ttft_ms.append(ttft)
                elif after.get("misses", 0) > before.get("misses", 0):
                    metrics.miss_next_turn_ttft_ms.append(ttft)
        # Deliberately stop after one local tool batch; this benchmark does not
        # execute further tool requests from the continuation.
    return metrics, None


class _ProxyThread:
    def __init__(self, upstream: str) -> None:
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "src"))
        from spec_agent.proxy import OpenAIChatCompletionsProxy

        self.loop = asyncio.new_event_loop()
        self.proxy = OpenAIChatCompletionsProxy(
            upstream, host="127.0.0.1", port=0,
            parallel_safe_tools={TOOL_NAME}, max_parallel_tools=4,
        )
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self._submit(self.proxy.start()).result(timeout=30)
        self.endpoint = f"http://127.0.0.1:{self.proxy.bound_port}"

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def diagnostics(self) -> dict[str, Any]:
        coordinator = self.proxy.coordinator
        return {
            "hits": coordinator.stats.get("speculative_hits", 0),
            "misses": coordinator.stats.get("speculative_misses", 0),
            "aborts": coordinator.stats.get("aborted_branches", 0),
            "calibration": coordinator.auditor.metrics(),
            "wasted_branch_budget": coordinator.budget.metrics(),
        }

    def close(self) -> None:
        self._submit(self.proxy.close()).result(timeout=30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=30)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="explicit provider or proxy base URL")
    parser.add_argument("--protocol", choices=("openai", "anthropic"), default="openai")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--mode", choices=("passthrough", "speculative", "both"), default="both")
    parser.add_argument("--model", default="")
    parser.add_argument("--api-key-env", default="", help="environment variable holding API key")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        endpoint, _ = _endpoint(args.endpoint)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    key_env = args.api_key_env or ("OPENAI_API_KEY" if args.protocol == "openai" else "ANTHROPIC_API_KEY")
    api_key = os.environ.get(key_env, "")
    if not api_key:
        parser.error(f"set {key_env} or pass --api-key-env")
    model = args.model or ("gpt-4o-mini" if args.protocol == "openai" else "claude-3-5-haiku-latest")
    headers = {"Content-Type": "application/json"}
    if args.protocol == "openai":
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        headers.update({"x-api-key": api_key, "anthropic-version": "2023-06-01"})
    modes = ("passthrough", "speculative") if args.mode == "both" else (args.mode,)
    results: dict[str, Any] = {}
    proxy_runner = None
    try:
        if "speculative" in modes:
            proxy_runner = _ProxyThread(endpoint)
        for mode in modes:
            target = proxy_runner.endpoint if mode == "speculative" and proxy_runner else endpoint
            try:
                metrics, _ = _run_trial(
                    target, args.protocol, model, headers, args.steps,
                    diagnostics=proxy_runner.diagnostics
                    if mode == "speculative" and proxy_runner else None,
                )
                results[mode] = metrics.summary()
            except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
                results[mode] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        results["speculative"] = {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        diagnostics = proxy_runner.diagnostics() if proxy_runner else None
        if proxy_runner:
            proxy_runner.close()
    print(json.dumps({
        "protocol": args.protocol, "endpoint": endpoint, "steps": args.steps,
        "mode": args.mode, "results": results,
        "proof_metrics": _proof_metrics(results),
        "proxy_diagnostics": diagnostics,
        "note": (
            "Latency metrics are descriptive and unpaired; token overhead is null unless "
            "complete provider usage for losing branches is instrumented. No speedup claim is made."
        ),
    }, indent=2, sort_keys=True))
    return 0 if all("error" not in value for value in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
