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
from spec_agent.core.engine import MAX_SPECULATIVE_BRANCHES
from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.core.calibration import CalibrationAuditor
from spec_agent.core.bayesian import GitWorkspaceFingerprint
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
    max_branches: int = 1,
    include_raw_tool_output: bool = False,
    calibration_persistence_path: Path | None = None,
) -> dict[str, Any]:
    executor = SubprocessTool(
        TOOL_BUILDERS,
        cwd=root,
        timeout_seconds=60,
        read_only_tools=tuple(TOOL_BUILDERS),
    )
    gate = AdaptiveSpeculationGate()
    workspace_fingerprint = GitWorkspaceFingerprint(root)
    calibration = CalibrationAuditor(
        persistence_path=calibration_persistence_path,
        workspace_fingerprint=(lambda: workspace_fingerprint())
        if calibration_persistence_path is not None else None,
    )
    engine = SpeculativeAgentEngine(
        target,
        world,
        verification_mode="abstract",
        abstract_state_extractor=benchmark_abstract_state,
        adaptive_gate=gate,
        max_speculative_branches=max_branches,
        calibration_auditor=calibration,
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
        step_record = {
            "step": index + 1,
            "tool": tool_record["tool_call"]["name"],
            "elapsed_seconds": elapsed,
            "verified": verified,
            "output_characters": len(result_record["content"]),
            **engine.last_step_metrics,
            **decision_data,
        }
        if include_raw_tool_output:
            step_record["tool_output"] = result_record["content"]
        records.append(step_record)

    return {
        "steps": records,
        "model_usage": {
            "target": target.usage_records[target_usage_start:],
            "world": world.usage_records[world_usage_start:],
        },
        "calibration_metrics": calibration.metrics(),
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
    parser.add_argument("--branches", type=int, default=1, help="maximum concurrent predicted outcomes per speculative step")
    parser.add_argument("--include-raw-tool-output", action="store_true", help="include potentially sensitive raw command output in the JSON report")
    parser.add_argument("--disable-streaming", action="store_true", help="use non-streaming target requests")
    parser.add_argument("--include-stream-usage", action="store_true", help="request final provider usage chunks when supported")
    parser.add_argument(
        "--calibration-state", type=Path, default=None,
        help="opt in to private, workspace-digest-bound rolling calibration state JSON",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/pipeline_benchmark.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not 1 <= args.branches <= MAX_SPECULATIVE_BRANCHES:
        parser.error(f"--branches must be between 1 and {MAX_SPECULATIVE_BRANCHES}")
    client, target_name, world_name = make_client()
    target = OpenAICompatibleTarget(
        client,
        target_name,
        temperature=0,
        streaming=not args.disable_streaming,
        include_stream_usage=args.include_stream_usage,
    )
    world = OpenAICompatibleWorldModel(client, world_name, temperature=0)
    root = args.root.resolve()

    baseline = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="sequential", max_branches=args.branches, include_raw_tool_output=args.include_raw_tool_output, calibration_persistence_path=args.calibration_state)
    ste = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="speculative", max_branches=args.branches, include_raw_tool_output=args.include_raw_tool_output, calibration_persistence_path=args.calibration_state)
    adaptive = await run_mode(root=root, steps=args.steps, target=target, world=world, mode="adaptive", max_branches=args.branches, include_raw_tool_output=args.include_raw_tool_output, calibration_persistence_path=args.calibration_state)
    report = {
        "benchmark": "live-openai-compatible-repository-agent",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(root),
        "target_model": target_name,
        "world_model": world_name,
        "steps_per_mode": args.steps,
        "max_speculative_branches": args.branches,
        "raw_tool_outputs_included": args.include_raw_tool_output,
        "streaming_target": not args.disable_streaming,
        "stream_usage_requested": args.include_stream_usage,
        "calibration_state_persisted": args.calibration_state is not None,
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
            "speculative_misses": sum(row["verified"] is False for row in ste["steps"]),
            "speculative_branches_started": sum(row.get("branch_count", 0) for row in ste["steps"]),
            "adaptive_branches_started": sum(row.get("branch_count", 0) for row in adaptive["steps"]),
            "speculative_cancellation_ms": sum(
                row.get("cancellation_latency_ms") or 0.0 for row in ste["steps"]
            ),
            "adaptive_cancellation_ms": sum(
                row.get("cancellation_latency_ms") or 0.0 for row in adaptive["steps"]
            ),
        },
        "cache_observation_note": (
            "Provider-reported cached prompt tokens are recorded when available; counters are telemetry, "
            "not proof of a specific KV block reuse or rollback complexity."
        ),
        "limitations": [
            "Real endpoint/model requests and repository commands; serving versions and load affect results.",
            "ASV canonicalizes both baseline and speculative tool observations; pytest duration is omitted from the target context.",
            "The pytest abstraction assumes outcome counts and exit code suffice for this task; this assumption is not a task-quality guarantee.",
            "Cancellation latency measures local asyncio task cleanup, not confirmed remote provider abort or compute savings.",
            "Brier and surprise are rolling descriptive metrics; Wilson-vs-Cantelli checks run only when a predictor supplies posterior concentration and are not calibration or distribution-shift guarantees.",
            "The built-in LLM world model does not supply posterior concentration, so this live benchmark will report zero Cantelli-bound audit samples unless paired with a Bayesian predictor."
            "Early dispatch is exercised only for tools declared read-only; the benchmark guard detects workspace changes after execution but cannot undo them.",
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
