"""Plot a JSON report emitted by benchmark_real_tools.py or run_agent_benchmark.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="real benchmark JSON report")
    parser.add_argument("--output", type=Path, default=Path("benchmark.png"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install the plotting extra: pip install -e '.[benchmark]'") from exc

    if "results" in data:
        labels = [row["tool"] for row in data["results"]]
        sequential = [row["sequential_real_tool"]["median_seconds"] for row in data["results"]]
        speculative = [row["overlapped_real_tool_and_cache_lookup"]["median_seconds"] for row in data["results"]]
        x = list(range(len(labels)))
        width = 0.36
        plt.bar([i - width / 2 for i in x], sequential, width, label="Sequential tool")
        plt.bar([i + width / 2 for i in x], speculative, width, label="Tool + replay cache")
        plt.xticks(x, labels, rotation=15, ha="right")
        plt.ylabel("Median wall-clock seconds")
        plt.legend()
    elif "baseline" in data and "speculative" in data:
        labels = [f"step {row['step']}" for row in data["baseline"]]
        plt.plot(labels, [row["elapsed_seconds"] for row in data["baseline"]], marker="o", label="Sequential")
        plt.plot(labels, [row["elapsed_seconds"] for row in data["speculative"]], marker="o", label="STE")
        plt.ylabel("Wall-clock seconds")
        plt.xticks(rotation=30, ha="right")
        plt.legend()
    else:
        raise SystemExit("Unrecognized report; expected benchmark_real_tools or run_agent_benchmark JSON")

    plt.title(f"Observed benchmark: {data.get('benchmark', 'spec-agent')}")
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
