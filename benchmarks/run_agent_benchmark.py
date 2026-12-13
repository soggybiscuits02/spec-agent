"""Run real agent steps with an OpenAI-compatible target and real commands.

Requires a configured endpoint and ``pip install -e '.[openai,test]'``. The
benchmark compares sequential, always-speculative, and adaptive-gate modes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spec_agent import AbstractToolState
from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.core.gate import AdaptiveSpeculationGate
from spec_agent.models.local_vllm import OpenAICompatibleTarget, OpenAICompatibleWorldModel
from spec_agent.tools import SubprocessTool, canonicalize_pytest_output, pytest_outcome_counts


TOOL_BUILDERS = {
    "git_status": lambda _args: ("git", "status", "--short", "--branch"),
    "git_head": lambda _args: ("git", "rev-parse", "--short", "HEAD"),
    "source_files": lambda _args: ("find", "src/spec_agent", "-type", "f", "-name", "*.py"),
    "read_readme": lambda _args: ("sed", "-n", "1,24p", "README.md"),
    "pytest_suite": lambda _args: (
        sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"
    ),
}

SYSTEM_PROMPT = (
    "You are testing a local repository-inspection agent. At each step, choose exactly one "
    "of these registered tools: git_status, git_head, source_files, read_readme, pytest_suite. "
    "Use an empty arguments object. After receiving output, briefly summarize it. Do not "
    "request other tools. The pytest tool runs this repository's tests."
)


def _pytest_summary(output: str) -> dict[str, int] | None:
    if not output.startswith("exit_code: 0\n"):
        return None
    counts = pytest_outcome_counts(output)
    failure_statuses = {"failed", "error", "errors", "xpassed"}
    if not counts or counts.get("passed", 0) == 0:
        return None
    if any(counts.get(status, 0) for status in failure_statuses):
        return None
    return counts


def benchmark_abstract_state(output: str) -> AbstractToolState:
    """Canonicalize only passing pytest summary time; preserve failure bytes."""
    match = re.match(r"\Aexit_code: (-?\d+)\nstdout:\n(.*)\nstderr:\n(.*)\Z", output, re.DOTALL)
    if match is None:
        return AbstractToolState(None, "raw-text-v1", {"text": output})

    exit_code = int(match.group(1))
    if _pytest_summary(output) is not None:
        canonical = canonicalize_pytest_output(output)
        return AbstractToolState(
            exit_code,
            "pytest-success-canonical-v1",
            {"canonical_output": canonical},
        )
    if exit_code != 0:
        # No normalization on failures: preserve complete diagnostics verbatim.
        return AbstractToolState(exit_code, "subprocess-failure-raw-v1", {"raw_output": output})
    return AbstractToolState(
        exit_code,
        "subprocess-output-v1",
        {"stdout": match.group(2), "stderr": match.group(3)},
    )


def make_client() -> tuple[Any, str, str]:
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise SystemExit("Install the extras first: pip install -e '.[openai,test]'") from exc
    target_model = os.getenv("SPEC_AGENT_TARGET_MODEL") or os.getenv("TARGET_MODEL")
    world_model = os.getenv("SPEC_AGENT_WORLD_MODEL") or os.getenv("SPEC_MODEL")
    base_url = (
        os.getenv("SPEC_AGENT_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
    )
    api_key = os.getenv("SPEC_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
    if not target_model or not world_model:
        raise SystemExit(
            "Set SPEC_AGENT_TARGET_MODEL/SPEC_AGENT_WORLD_MODEL (or TARGET_MODEL/SPEC_MODEL). "
            "For a compatible endpoint, set SPEC_AGENT_BASE_URL or OPENAI_API_BASE."
        )
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=float(os.getenv("SPEC_AGENT_REQUEST_TIMEOUT", "120")),
    )
    return client, target_model, world_model


async def run_mode(
    *,
    root: Path,
    steps: int,
    target: OpenAICompatibleTarget,
    world: OpenAICompatibleWorldModel,
    mode: str,
) -> dict[str, Any]:
    executor = SubprocessTool(TOOL_BUILDERS, cwd=root, timeout_seconds=60)
    gate = AdaptiveSpeculationGate()
    engine = SpeculativeAgentEngine(
        target,
        world,
        verification_mode="abstract",
        abstract_state_extractor=benchmark_abstract_state,
        adaptive_gate=gate,
    )
    history: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Inspect this repository and report what you find."},
    ]
    records: list[dict[str, Any]] = []
    target_usage_start = len(target.usage_records)
    world_usage_start = len(world.usage_records)

    for index in range(steps):
        if mode == "speculative":
            history, elapsed, verified = await engine.execute_step_speculative(history, executor)
            decision_data = {"route": "always_speculative"}
        elif mode == "adaptive":
            history, elapsed, verified, decision = await engine.execute_step_adaptive(history, executor)
            decision_data = {
                "route": "speculative" if decision.should_speculate else "sequential",
                "estimated_saving_ms": decision.expected_saving_ms,
                "estimated_tool_ms": decision.estimated_tool_ms,
                "estimated_hit_rate": decision.estimated_hit_rate,
                "reason": decision.reason,
            }
        elif mode == "sequential":
            history, elapsed = await engine.execute_step_sequential(history, executor)
            verified = None
            decision_data = {"route": "sequential"}
        else:
            raise ValueError(f"unknown benchmark mode: {mode}")

        tool_record = next(
            record for record in reversed(history)
            if record.get("role") == "assistant" and "tool_call" in record
        )
        result_record = next(record for record in reversed(history) if record.get("role") == "tool")
        records.append({
            "step": index + 1,
            "tool": tool_record["tool_call"]["name"],
            "elapsed_seconds": elapsed,
            "verified": verified,
            "output_characters": len(result_record["content"]),
            **decision_data,
        })

    return {
        "steps": records,
        "model_usage": {
            "target": target.usage_records[target_usage_start:],
            "world": world.usage_records[world_usage_start:],
        },
        "gate_profiles": {
            name: {
                "tool_latencies_ms": profile.latencies_ms,
                "prediction_hits": profile.hits,
                "speculative_attempts": profile.total,
            }
            for name, profile in gate.profiles.items()
        },
    }


async def main_async() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/agent_benchmark.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    client, target_name, world_name = make_client()
    target = OpenAICompatibleTarget(client, target_name, temperature=0)
    world = OpenAICompatibleWorldModel(client, world_name, temperature=0)
    root = args.root.resolve()

    baseline = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="sequential")
    ste = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="speculative")
    adaptive = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="adaptive")
    report = {
        "benchmark": "live-openai-compatible-repository-agent",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(root),
        "target_model": target_name,
        "world_model": world_name,
        "steps_per_mode": args.steps,
        "tool_commands": sorted(TOOL_BUILDERS),
        "artificial_delays": False,
        "verification_policy": "ASV canonical state: subprocess exit code/schema, pytest outcome counts; test duration excluded from target context",
        "baseline": baseline,
        "speculative": ste,
        "adaptive": adaptive,
        "summary": {
            "baseline_total_seconds": sum(row["elapsed_seconds"] for row in baseline["steps"]),
            "speculative_total_seconds": sum(row["elapsed_seconds"] for row in ste["steps"]),
            "adaptive_total_seconds": sum(row["elapsed_seconds"] for row in adaptive["steps"]),
            "speculative_verified_predictions": sum(row["verified"] is True for row in ste["steps"]),
            "adaptive_verified_predictions": sum(row["verified"] is True for row in adaptive["steps"]),
            "adaptive_bypasses": sum(row["route"] == "sequential" for row in adaptive["steps"]),
        },
        "cache_observation_note": (
            "Provider-reported cached prompt tokens are recorded when available; counters are telemetry, "
            "not proof of a specific KV block reuse or rollback complexity."
        ),
        "limitations": [
            "Real endpoint/model requests and repository commands; serving versions and load affect results.",
            "ASV canonicalizes both baseline and speculative tool observations; pytest duration is omitted from the target context.",
            "The pytest abstraction assumes outcome counts and exit code suffice for this task; this assumption is not a task-quality guarantee.",
            "A single run is not a general performance or task-quality guarantee.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Full report written to {args.output}")
    await client.close()


if __name__ == "__main__":
    asyncio.run(main_async())
