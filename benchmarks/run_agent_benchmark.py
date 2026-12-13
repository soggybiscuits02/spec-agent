"""Run ten real agent steps against an OpenAI-compatible model and real tools.

Requires a configured endpoint and ``pip install -e '.[openai]'``. This is the
full STE benchmark; it executes only the read-only tools registered below.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spec_agent.core.engine import SpeculativeAgentEngine
from spec_agent.models.local_vllm import OpenAICompatibleTarget, OpenAICompatibleWorldModel
from spec_agent.tools import SubprocessTool


TOOL_BUILDERS = {
    "git_status": lambda _args: ("git", "status", "--short", "--branch"),
    "git_head": lambda _args: ("git", "rev-parse", "--short", "HEAD"),
    "source_files": lambda _args: ("find", "src/spec_agent", "-type", "f", "-name", "*.py"),
    "read_readme": lambda _args: ("sed", "-n", "1,24p", "README.md"),
}

SYSTEM_PROMPT = (
    "You are testing a local repository-inspection agent. At each step, choose exactly one "
    "of these read-only tools: git_status, git_head, source_files, read_readme. Use an empty "
    "arguments object. After receiving output, briefly summarize it. Do not request other tools."
)


def make_client() -> tuple[Any, str, str]:
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise SystemExit("Install the provider extra first: pip install -e '.[openai]'") from exc
    target_model = os.getenv("SPEC_AGENT_TARGET_MODEL")
    world_model = os.getenv("SPEC_AGENT_WORLD_MODEL")
    if not target_model or not world_model:
        raise SystemExit(
            "Set SPEC_AGENT_TARGET_MODEL and SPEC_AGENT_WORLD_MODEL. "
            "For local vLLM, also set SPEC_AGENT_BASE_URL (and an API key if required)."
        )
    client = AsyncOpenAI(
        base_url=os.getenv("SPEC_AGENT_BASE_URL"),
        api_key=os.getenv("SPEC_AGENT_API_KEY", "EMPTY"),
        timeout=float(os.getenv("SPEC_AGENT_REQUEST_TIMEOUT", "120")),
    )
    return client, target_model, world_model


async def run_mode(
    *,
    root: Path,
    steps: int,
    target: OpenAICompatibleTarget,
    world: OpenAICompatibleWorldModel,
    speculative: bool,
) -> list[dict[str, Any]]:
    executor = SubprocessTool(TOOL_BUILDERS, cwd=root, timeout_seconds=20)
    engine = SpeculativeAgentEngine(target, world, verification_mode="exact")
    history: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Inspect this repository using the allowed read-only tools."},
    ]
    records: list[dict[str, Any]] = []
    for index in range(steps):
        if speculative:
            history, elapsed, verified = await engine.execute_step_speculative(history, executor)
        else:
            history, elapsed = await engine.execute_step_sequential(history, executor)
            verified = None
        tool_record = next(record for record in reversed(history) if record.get("role") == "assistant" and "tool_call" in record)
        result_record = next(record for record in reversed(history) if record.get("role") == "tool")
        records.append({
            "step": index + 1,
            "tool": tool_record["tool_call"]["name"],
            "elapsed_seconds": elapsed,
            "verified": verified,
            "output_characters": len(result_record["content"]),
        })
    return records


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

    baseline = await run_mode(root=root, steps=args.steps, target=target, world=world, speculative=False)
    ste = await run_mode(root=root, steps=args.steps, target=target, world=world, speculative=True)
    report = {
        "benchmark": "live-openai-compatible-agent-read-only-tools",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(root),
        "target_model": target_name,
        "world_model": world_name,
        "steps_per_mode": args.steps,
        "tool_commands": sorted(TOOL_BUILDERS),
        "artificial_delays": False,
        "baseline": baseline,
        "speculative": ste,
        "summary": {
            "baseline_total_seconds": sum(row["elapsed_seconds"] for row in baseline),
            "speculative_total_seconds": sum(row["elapsed_seconds"] for row in ste),
            "verified_predictions": sum(row["verified"] is True for row in ste),
            "prediction_count": len(ste),
        },
        "notes": [
            "Real model requests and real read-only subprocess calls; endpoint/model versions affect reproducibility.",
            "The speculative model predicts tool text; exact-match verification is used.",
            "This run is one trace, not a general performance or task-quality guarantee.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Full report written to {args.output}")
    await client.close()


if __name__ == "__main__":
    asyncio.run(main_async())
