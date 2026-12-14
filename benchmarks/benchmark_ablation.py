#!/usr/bin/env python3
"""Deterministic localhost HTTP/SSE ablation; no live model/provider is used.

The trace mixes a warm, duration-varying pytest-like observation with a
high-entropy, changing git-diff-like observation. It measures protocol hits,
wasted branches, and exact upstream prefix identity at t+2 after accepted
splices, plus a bimodal K=1/K=2 branch-cost comparison. It does not measure
live-LLM latency, provider-side cancellation, or speedups.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spec_agent.core.bayesian import BayesianOutcomeModel
from spec_agent.core.budget import EpisodeBudgetController
from spec_agent.core.gate import AdaptiveSpeculationGate, GateDecision
from spec_agent.core.prediction import OutcomePrediction
from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.proxy_turn import ContextualToolCall
from spec_agent.tools.canonicalize import canonicalize_pytest_output

STABLE_TOOL = "pytest"
VOLATILE_TOOL = "git_diff"
STABLE_ARGS = {"suite": "repo"}
VOLATILE_ARGS = {"path": "."}


@dataclass
class TraceStats:
    expected_candidate_calls: set[str] = field(default_factory=set)
    candidate_prompts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    accepted_candidate_prompts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    checked_followups: set[str] = field(default_factory=set)
    upstream_prefix_checks: list[bool] = field(default_factory=list)
    continuation_requests: dict[str, int] = field(default_factory=dict)
    attempts_by_tool: dict[str, int] = field(default_factory=dict)
    hits_by_tool: dict[str, int] = field(default_factory=dict)
    waste_by_tool: dict[str, int] = field(default_factory=dict)
    tool_by_call: dict[str, str] = field(default_factory=dict)


class FixedProfileAdaptiveGate(AdaptiveSpeculationGate):
    """Use the production adaptive rule with a fixed, deterministic cost profile."""

    def __init__(self) -> None:
        super().__init__(
            default_tool_latency_ms=800,
            prediction_latency_ms=2,
            continuation_latency_ms=100,
            rollback_latency_ms=200,
            min_hit_rate=0.25,
            known_fast_tools=frozenset(),
        )

    def record_tool_latency(self, tool_name: str, latency_ms: float) -> None:
        return None

    def record_telemetry(self, tool_name: str, **_kwargs: Any) -> None:
        return None


class AlwaysSpeculateGate(AdaptiveSpeculationGate):
    """No-gate ablation: bypass the adaptive decision for every available guess."""

    def choose_branch_width(self, tool_name: str, outcomes, **_kwargs: Any) -> GateDecision:
        return GateDecision(
            tool_name=tool_name, should_speculate=True, expected_saving_ms=0.0,
            estimated_tool_ms=0.0, estimated_prediction_ms=0.0,
            estimated_continuation_ms=0.0, estimated_hit_rate=1.0,
            reason="ablation disables the adaptive gate", branch_width=1,
        )


class BimodalPredictor:
    """Controlled two-state predictor used only for protocol ablation."""

    def observe(self, _call: ContextualToolCall, _output: str) -> None:
        return None

    def posterior_outcomes(self, _call: ContextualToolCall, top_k: int = 1):
        return [OutcomePrediction("PASS", 0.55), OutcomePrediction("FAIL_A", 0.45)][:top_k]


class FixedBimodalGate(AdaptiveSpeculationGate):
    def record_tool_latency(self, tool_name: str, latency_ms: float) -> None:
        return None

    def record_telemetry(self, tool_name: str, **_kwargs: Any) -> None:
        return None


def _canonicalizer(config: str):
    return (lambda value: value) if config == "no_asv" else canonicalize_pytest_output


def _tool_for_turn(turn: int, stable_turns: int) -> str:
    return STABLE_TOOL if turn < stable_turns else VOLATILE_TOOL


def _args_for_tool(tool_name: str) -> dict[str, Any]:
    return dict(STABLE_ARGS if tool_name == STABLE_TOOL else VOLATILE_ARGS)


def _stable_output(duration: str) -> str:
    return f"exit_code: 0\nstdout:\n17 passed in {duration}\nstderr:\n"


def _volatile_output(turn: int) -> str:
    return f"git diff --stat: changed-file-{turn:02d}.txt | {turn + 3} insertions(+), {turn} deletions(-)"


def _tool_event(turn: int, tool_name: str) -> bytes:
    call = {
        "id": f"fc_{turn}", "type": "function_call", "call_id": f"call_{turn}",
        "name": tool_name,
        "arguments": json.dumps(_args_for_tool(tool_name), separators=(",", ":")),
    }
    payload = {"type": "response.completed", "response": {
        "id": f"resp_tool_{turn}", "object": "response", "status": "completed", "output": [call],
    }}
    return b"event: response.completed\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _continuation() -> bytes:
    payload = {"type": "response.completed", "response": {
        "id": "resp_continuation", "object": "response", "status": "completed", "output": [{
            "id": "msg_continuation", "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "analysis continued"}],
        }],
    }}
    return b"event: response.completed\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _bimodal_continuation(output: str) -> bytes:
    payload = {"type": "response.completed", "response": {
        "id": f"resp_after_{output}", "object": "response", "status": "completed", "output": [{
            "id": f"msg_after_{output}", "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": f"continued from {output}"}],
        }],
    }}
    return b"event: response.completed\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _assistant_history_item() -> dict[str, Any]:
    return {
        "id": "msg_continuation", "type": "message", "role": "assistant",
        "content": [{"type": "output_text", "text": "analysis continued"}],
    }


async def _read_request(reader: asyncio.StreamReader) -> tuple[str, dict[str, Any]]:
    line = await reader.readline()
    headers: dict[str, str] = {}
    while True:
        item = await reader.readline()
        if item in (b"\r\n", b"\n", b""):
            break
        name, value = item.decode().split(":", 1)
        headers[name.lower()] = value.strip()
    body = await reader.readexactly(int(headers.get("content-length", "0")))
    return line.decode().split()[1], json.loads(body)


async def _send_sse(writer: asyncio.StreamWriter, data: bytes) -> None:
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: "
        + str(len(data)).encode() + b"\r\nConnection: close\r\n\r\n" + data
    )
    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def _post(port: int, body: dict[str, Any]) -> bytes:
    encoded = json.dumps(body, separators=(",", ":")).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
        b"Authorization: Bearer deterministic-ablation\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(encoded)}\r\nConnection: close\r\n\r\n".encode() + encoded
    )
    await writer.drain()
    while True:
        line = await reader.readline()
        if not line or line in (b"\r\n", b"\n"):
            break
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    return response


async def run_configuration(config: str, *, stable_turns: int, volatile_turns: int) -> dict[str, Any]:
    stats = TraceStats()
    turns = stable_turns + volatile_turns
    canonicalizer = _canonicalizer(config)

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            _, body = await _read_request(reader)
            items = body.get("input", [])
            if not isinstance(items, list):
                items = []
            if items and isinstance(items[-1], dict) and items[-1].get("type") == "function_call_output":
                call_id = str(items[-1].get("call_id", ""))
                stats.continuation_requests[call_id] = stats.continuation_requests.get(call_id, 0) + 1
                if call_id in stats.expected_candidate_calls and call_id not in stats.candidate_prompts:
                    stats.candidate_prompts[call_id] = json.loads(json.dumps(items))
                await _send_sse(writer, _continuation())
                return
            for call_id, candidate_prompt in list(stats.accepted_candidate_prompts.items()):
                if call_id in stats.checked_followups:
                    continue
                match = (
                    len(items) > len(candidate_prompt)
                    and items[:len(candidate_prompt)] == candidate_prompt
                    and isinstance(items[len(candidate_prompt)], dict)
                    and items[len(candidate_prompt)].get("type") == "message"
                    and items[len(candidate_prompt)].get("role") == "assistant"
                )
                stats.upstream_prefix_checks.append(match)
                stats.checked_followups.add(call_id)
            turn = -1
            for item in reversed(items):
                if isinstance(item, dict) and item.get("role") == "user":
                    content = item.get("content", "")
                    if isinstance(content, str) and content.startswith("turn:"):
                        try:
                            turn = int(content.split(":", 1)[1])
                            break
                        except ValueError:
                            pass
            await _send_sse(writer, _tool_event(turn, _tool_for_turn(turn, stable_turns)))
        except (asyncio.IncompleteReadError, ConnectionError, ValueError, KeyError):
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = int(server.sockets[0].getsockname()[1])
    gate = AlwaysSpeculateGate() if config == "no_gate" else FixedProfileAdaptiveGate()
    model = BayesianOutcomeModel(lambda call: call.context_key, canonicalize=canonicalizer)
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        adaptive_gate=gate, bayesian_model=model, output_canonicalizer=canonicalizer,
        enable_session_rewrites=config != "no_rewrite", prefetch_ready_timeout_seconds=1.0,
        episode_budget_controller=EpisodeBudgetController(
            max_wasted_continuation_tokens=4096, max_aborted_branches=32,
            max_consecutive_misses=3,
        ),
    ).start()
    context = proxy.coordinator._session_context
    stable_call = ContextualToolCall(STABLE_TOOL, STABLE_ARGS, context)
    volatile_call = ContextualToolCall(VOLATILE_TOOL, VOLATILE_ARGS, context)
    for _ in range(100):
        model.observe(stable_call, _stable_output("0.24s"))
    for seed in range(12):
        model.observe(volatile_call, f"git diff --stat: seed-file-{seed:02d}.txt changed")

    history: list[dict[str, Any]] = []
    try:
        for turn in range(turns):
            tool_name = _tool_for_turn(turn, stable_turns)
            call_id = f"call_{turn}"
            stats.tool_by_call[call_id] = tool_name
            history.append({"role": "user", "content": f"turn:{turn}"})
            stats.expected_candidate_calls.add(call_id)
            before = int(proxy.coordinator.summary()["prefetch_attempts"])
            await _post(proxy.bound_port, {
                "model": "local-protocol-test", "stream": True, "max_output_tokens": 32,
                "input": json.loads(json.dumps(history)),
            })
            launched = int(proxy.coordinator.summary()["prefetch_attempts"]) > before
            if not launched:
                stats.expected_candidate_calls.discard(call_id)
            else:
                stats.attempts_by_tool[tool_name] = stats.attempts_by_tool.get(tool_name, 0) + 1
                for _ in range(100):
                    if call_id in stats.candidate_prompts:
                        break
                    await asyncio.sleep(0.001)
            assistant_call = {
                "id": f"fc_{turn}", "type": "function_call", "call_id": call_id,
                "name": tool_name,
                "arguments": json.dumps(_args_for_tool(tool_name), separators=(",", ":")),
            }
            actual = _stable_output("0.25s") if tool_name == STABLE_TOOL else _volatile_output(turn)
            result_history = json.loads(json.dumps(history)) + [
                assistant_call,
                {"type": "function_call_output", "call_id": call_id, "output": actual},
            ]
            hits_before = int(proxy.coordinator.summary()["speculative_hits"])
            await _post(proxy.bound_port, {
                "model": "local-protocol-test", "stream": True, "max_output_tokens": 32,
                "input": result_history,
            })
            hit = int(proxy.coordinator.summary()["speculative_hits"]) > hits_before
            if launched:
                if hit:
                    stats.hits_by_tool[tool_name] = stats.hits_by_tool.get(tool_name, 0) + 1
                    prompt = stats.candidate_prompts.get(call_id)
                    if prompt is not None:
                        stats.accepted_candidate_prompts[call_id] = prompt
                else:
                    stats.waste_by_tool[tool_name] = stats.waste_by_tool.get(tool_name, 0) + 1
            history = result_history + [_assistant_history_item()]
        await asyncio.sleep(0.05)
        summary = proxy.coordinator.summary()
        checks = len(stats.upstream_prefix_checks)
        return {
            "configuration": config,
            "stable_speculated_turns": stats.attempts_by_tool.get(STABLE_TOOL, 0),
            "stable_hits": stats.hits_by_tool.get(STABLE_TOOL, 0),
            "volatile_speculated_turns": stats.attempts_by_tool.get(VOLATILE_TOOL, 0),
            "volatile_hits": stats.hits_by_tool.get(VOLATILE_TOOL, 0),
            "speculated_turns": int(summary["prefetch_attempts"]),
            "protocol_hits": int(summary["speculative_hits"]),
            "protocol_hit_rate": round(int(summary["speculative_hits"]) / int(summary["prefetch_attempts"]), 4) if summary["prefetch_attempts"] else 0.0,
            "wasted_branches": int(summary["aborted_branches"]),
            "stable_wasted_branches": stats.waste_by_tool.get(STABLE_TOOL, 0),
            "volatile_wasted_branches": stats.waste_by_tool.get(VOLATILE_TOOL, 0),
            "upstream_prefix_match_rate": round(sum(stats.upstream_prefix_checks) / checks, 4) if checks else None,
            "upstream_prefix_checks": checks,
            "session_history_rewrites": int(summary["session_history_rewrite_hits"]),
            "turns": turns,
        }
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


async def run_bimodal_case(max_branches: int, turns: int) -> dict[str, Any]:
    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            _, body = await _read_request(reader)
            items = body.get("input", [])
            if items and isinstance(items[-1], dict) and items[-1].get("type") == "function_call_output":
                await _send_sse(writer, _bimodal_continuation(str(items[-1].get("output", ""))))
                return
            turn = 0
            for item in reversed(items):
                if isinstance(item, dict) and item.get("role") == "user":
                    text = item.get("content", "")
                    if isinstance(text, str) and text.startswith("bimodal:"):
                        turn = int(text.split(":", 1)[1])
                        break
            function_call = {
                "id": f"bimodal_fc_{turn}", "type": "function_call",
                "call_id": f"bimodal_call_{turn}", "name": "assertion_suite",
                "arguments": '{"suite":"alternating"}',
            }
            event = {"type": "response.completed", "response": {
                "id": f"bimodal_resp_{turn}", "object": "response", "status": "completed",
                "output": [function_call],
            }}
            data = b"event: response.completed\ndata: " + json.dumps(event, separators=(",", ":")).encode() + b"\n\n"
            await _send_sse(writer, data)
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            writer.close()
            try:
                await writer.wait_closed()
            except ConnectionError:
                pass

    server = await asyncio.start_server(upstream, "127.0.0.1", 0)
    upstream_port = int(server.sockets[0].getsockname()[1])
    gate = FixedBimodalGate(
        default_tool_latency_ms=1000,
        prediction_latency_ms=1,
        continuation_latency_ms=100,
        rollback_latency_ms=100,
        known_fast_tools=frozenset(),
    )
    proxy = await OpenAIChatCompletionsProxy(
        f"http://127.0.0.1:{upstream_port}/v1", port=0,
        adaptive_gate=gate, bayesian_model=BimodalPredictor(),
        max_prefetch_branches=max_branches, max_concurrent_prefetches=4,
        prefetch_ready_timeout_seconds=0.5,
    ).start()
    history: list[dict[str, Any]] = []
    try:
        for turn in range(turns):
            history.append({"role": "user", "content": f"bimodal:{turn}"})
            await _post(proxy.bound_port, {
                "model": "local-bimodal", "stream": True, "max_output_tokens": 32,
                "input": json.loads(json.dumps(history)),
            })
            actual = "PASS" if turn % 2 == 0 else "FAIL_A"
            call = {
                "id": f"bimodal_fc_{turn}", "type": "function_call",
                "call_id": f"bimodal_call_{turn}", "name": "assertion_suite",
                "arguments": '{"suite":"alternating"}',
            }
            result_history = json.loads(json.dumps(history)) + [
                call,
                {"type": "function_call_output", "call_id": f"bimodal_call_{turn}", "output": actual},
            ]
            await _post(proxy.bound_port, {
                "model": "local-bimodal", "stream": True, "max_output_tokens": 32,
                "input": result_history,
            })
            history = result_history + [{
                "id": f"bimodal_msg_{turn}", "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": f"continued from {actual}"}],
            }]
        summary = proxy.coordinator.summary()
        misses = int(summary["speculative_misses"])
        hits = int(summary["speculative_hits"])
        guessed_turns = hits + misses
        wasted = int(summary["aborted_branches"])
        return {
            "max_branches": max_branches,
            "turns": turns,
            "guessed_turns": guessed_turns,
            "candidate_branches_launched": int(summary["prefetch_attempts"]),
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / guessed_turns, 4) if guessed_turns else 0.0,
            "wasted_branches": wasted,
            "losing_sibling_branches": max(0, wasted - misses * max_branches),
            "budget_wasted_branches": proxy.coordinator.budget.wasted_branches,
        }
    finally:
        await proxy.close()
        server.close()
        await server.wait_closed()


async def run_bimodal_comparison(turns: int) -> dict[str, Any]:
    single = await run_bimodal_case(1, turns)
    multi = await run_bimodal_case(2, turns)
    return {
        "workload": "alternating PASS / FAIL_A with fixed 0.55 / 0.45 posterior",
        "single_branch": single,
        "multi_branch": multi,
        "hit_rate_recovery": round(multi["hit_rate"] - single["hit_rate"], 4),
        "extra_candidate_branches": multi["candidate_branches_launched"] - single["candidate_branches_launched"],
        "extra_losing_sibling_branches": multi["losing_sibling_branches"],
    }


async def main_async(stable_turns: int, volatile_turns: int, bimodal_turns: int):
    results = []
    for config in ("full", "no_asv", "no_gate", "no_rewrite"):
        results.append(await run_configuration(config, stable_turns=stable_turns, volatile_turns=volatile_turns))
    bimodal = await run_bimodal_comparison(bimodal_turns)
    return results, bimodal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stable-turns", type=int, default=8)
    parser.add_argument("--volatile-turns", type=int, default=6)
    parser.add_argument("--bimodal-turns", type=int, default=12)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/results/ablation_2026-12-13.md")
    args = parser.parse_args()
    if args.stable_turns < 2 or args.volatile_turns < 2 or args.bimodal_turns < 2:
        parser.error("stable, volatile, and bimodal turn counts must all be at least 2")
    results, bimodal = asyncio.run(main_async(args.stable_turns, args.volatile_turns, args.bimodal_turns))
    report = {
        "benchmark": "deterministic localhost HTTP/SSE protocol ablation",
        "report_date": "2026-12-13",
        "workload": {
            "stable_tool": "pytest-like success summary with changing duration, canonical outcome fixed",
            "volatile_tool": "git-diff-like output changes every turn",
            "stable_turns": args.stable_turns,
            "volatile_turns": args.volatile_turns,
            "stable_prior_observations": 100,
            "volatile_prior_outcomes": 12,
            "bimodal_turns": args.bimodal_turns,
        },
        "results": results,
        "bimodal_comparison": bimodal,
        "limitations": [
            "Measures controlled protocol hit rates, wasted speculative branches, and exact upstream prefix identity on t+2 follow-ups after accepted splices.",
            "Stable, volatile, and bimodal outcomes are deterministic synthetic fixtures over real local HTTP/SSE proxy traffic.",
            "Does not measure live-LLM latency, provider-side cancellation, KV-cache reuse, or speedups.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Deterministic Localhost Ablation", "",
        "This is a controlled protocol test using real loopback HTTP/SSE traffic. It mixes a warm, duration-varying pytest-like tool with a high-entropy, changing git-diff-like tool. It measures hit rates on speculated turns, wasted branches, and exact upstream prefix identity on t+2 follow-ups after accepted splices. **It is not a live-LLM latency benchmark and does not establish speedups.**",
        "",
        f"Stable turns: {args.stable_turns}; volatile turns: {args.volatile_turns}. Raw machine-readable report: `{json_path.name}`.", "",
        "| Configuration | Stable hits / speculated | Volatile hits / speculated | Wasted branches | t+2 upstream prefix match |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results:
        rate = "N/A (no accepted follow-up)" if row["upstream_prefix_match_rate"] is None else f"{row['upstream_prefix_match_rate']:.1%}"
        lines.append(f"| {row['configuration']} | {row['stable_hits']} / {row['stable_speculated_turns']} | {row['volatile_hits']} / {row['volatile_speculated_turns']} | {row['wasted_branches']} | {rate} |")
    single, multi = bimodal["single_branch"], bimodal["multi_branch"]
    lines += [
        "", "## Bimodal alternating-outcome comparison", "",
        "A local predictor assigns PASS/FAIL_A probabilities 0.55/0.45 while the synthetic tool alternates the actual result.", "",
        "| Max branches | Candidate branches launched | Hits / guessed turns | Hit rate | Misses | Wasted branches | Losing sibling branches |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| 1 | {single['candidate_branches_launched']} | {single['hits']} / {single['guessed_turns']} | {single['hit_rate']:.1%} | {single['misses']} | {single['wasted_branches']} | 0 |",
        f"| 2 | {multi['candidate_branches_launched']} | {multi['hits']} / {multi['guessed_turns']} | {multi['hit_rate']:.1%} | {multi['misses']} | {multi['wasted_branches']} | {multi['losing_sibling_branches']} |",
        "",
        f"K=2 hit-rate recovery: {bimodal['hit_rate_recovery']:.1%}; extra candidates launched: {bimodal['extra_candidate_branches']}; losing sibling branches canceled and charged: {bimodal['extra_losing_sibling_branches']}.",
        "",
        "## Scope and limitations", "",
    ]
    lines += [f"- {item}" for item in report["limitations"]]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)
    print(json_path)
    for row in results:
        print(json.dumps(row, sort_keys=True))
    print(json.dumps(bimodal, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
