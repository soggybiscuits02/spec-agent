"""Measure real read-only subprocess calls and exact-output replay predictions.

No artificial sleeps, mocked tools, or generated benchmark timings are used.
This tool-only benchmark intentionally excludes target-model continuation
latency; see ``run_agent_benchmark.py`` for a full live-model measurement.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spec_agent.core.engine import ToolCall
from spec_agent.core.verifier import VerificationGate
from spec_agent.tools import ObservedOutputCache, SubprocessTool


COMMANDS: dict[str, tuple[str, ...]] = {
    "git_status": ("git", "status", "--short", "--branch"),
    "git_head": ("git", "rev-parse", "HEAD"),
    "source_files": ("find", "src/spec_agent", "-type", "f", "-name", "*.py"),
}


def build_tool(root: Path) -> SubprocessTool:
    return SubprocessTool(
        {name: (lambda _args, argv=argv: argv) for name, argv in COMMANDS.items()},
        cwd=root,
        timeout_seconds=15,
    )


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": percentile95(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


async def run(root: Path, iterations: int) -> dict[str, Any]:
    tool = build_tool(root)
    cache = ObservedOutputCache()
    records: list[dict[str, Any]] = []

    for name, argv in COMMANDS.items():
        call = ToolCall(name, {})
        # Prime prediction with an actual execution in this working tree.
        observed = await tool(call)
        cache.observe(call, observed)

        sequential: list[float] = []
        speculative: list[float] = []
        matches = 0
        output_hashes: set[str] = set()
        for _ in range(iterations):
            start = time.perf_counter()
            actual = await tool(call)
            sequential.append(time.perf_counter() - start)
            output_hashes.add(hashlib.sha256(actual.encode()).hexdigest())

            start = time.perf_counter()
            actual, predicted = await asyncio.gather(tool(call), cache(call, []))
            speculative.append(time.perf_counter() - start)
            matches += VerificationGate.verify(predicted, actual, "exact")
            output_hashes.add(hashlib.sha256(actual.encode()).hexdigest())
            # Keep the cache synchronized if the repository changes mid-run.
            cache.observe(call, actual)

        records.append({
            "tool": name,
            "argv": list(argv),
            "runs_per_mode": iterations,
            "prediction_source": "cached output from one prior real command execution",
            "prediction_matches": matches,
            "prediction_accuracy": matches / iterations,
            "output_sha256_values": sorted(output_hashes),
            "sequential_samples_seconds": sequential,
            "overlapped_samples_seconds": speculative,
            "sequential_real_tool": summarize(sequential),
            "overlapped_real_tool_and_cache_lookup": summarize(speculative),
        })

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    working_tree_dirty = bool(subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip())
    return {
        "benchmark": "real-read-only-subprocess-and-exact-replay-cache",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": ".",
        "source_revision": revision,
        "working_tree_dirty": working_tree_dirty,
        "platform": platform.platform(),
        "python_version": __import__("sys").version.split()[0],
        "iterations_per_command_per_mode": iterations,
        "commands_are_read_only": True,
        "artificial_delays": False,
        "target_model_included": False,
        "limitations": [
            "This measures real subprocess latency and a warm exact-output cache, not a learned world model.",
            "It excludes target-model call and continuation latency; it is not end-to-end agent speedup.",
            "Commands and timings are specific to this repository and execution environment.",
        ],
        "results": records,
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Real Tool Benchmark Report",
        "",
        f"- Measured at: `{report['measured_at_utc']}`",
        f"- Repository root: `{report['repository_root']}`",
        f"- Source revision: `{report['source_revision']}` (dirty working tree: {report['working_tree_dirty']})",
        f"- Platform: `{report['platform']}`; Python `{report['python_version']}`",
        f"- Repetitions: {report['iterations_per_command_per_mode']} per command and mode",
        "- Execution: actual read-only subprocess calls; no artificial delays",
        "- Scope: tool-only; target-model latency is not included",
        "",
        "This report records observed measurements in one environment. The predictor is an exact-output cache primed by a prior real execution, not a learned model. Do not interpret these figures as end-to-end STE or SWE-bench results.",
        "",
        "| Tool | Real sequential median (ms) | Real tool + cache median (ms) | Exact matches |",
        "|---|---:|---:|---:|",
    ]
    for item in report["results"]:
        seq = item["sequential_real_tool"]["median_seconds"] * 1000
        spec = item["overlapped_real_tool_and_cache_lookup"]["median_seconds"] * 1000
        lines.append(
            f"| `{item['tool']}` | {seq:.3f} | {spec:.3f} | "
            f"{item['prediction_matches']}/{item['runs_per_mode']} |"
        )
    lines += ["", "Raw samples and output hashes are in the paired JSON file.", ""]
    return "\n".join(lines)


async def main_async() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository working tree")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/real_tool_benchmark.json"),
        help="JSON output path (a matching .md report is written beside it)",
    )
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    root = args.root.resolve()
    report = await run(root, args.iterations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(markdown_report(report))
    print(markdown_report(report))
    print(f"JSON: {args.output}")
    print(f"Markdown: {markdown_path}")


if __name__ == "__main__":
    asyncio.run(main_async())
