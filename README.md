# spec-agent

**Speculative Tool Execution (STE) for asynchronous AI agents**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research_prototype-orange.svg)]()

`spec-agent` is an experimental runtime that overlaps a predicted tool response and a target model's next continuation with the real tool call. A verification gate accepts or rejects the prediction; misses are recomputed using the real output.

> **Honest scope:** this repository includes real subprocess benchmarks and an optional full live-model benchmark. There are no sleep-based performance demos or claimed SWE-bench results. The checked-in tool trace is a measurement from one environment, and its replay predictor is a warm exact-output cache—not a learned world model. The runtime snapshots Python history; it does not implement provider KV-cache rollback.

## How it works

```text
                         target model: tool call
                                  |
                    +-------------+-------------+
                    |                           |
             real read-only tool         speculative world model
                    |                           |
                real output              target continuation
                    +-------------+-------------+
                                  |
                         verification gate
                         /              \
                   verified              mismatch
                      |                     |
              commit candidate      discard candidate; rerun
                                    target on real output
```

Only the real executor touches the environment, and it is called once. On a mismatch, the speculative continuation is discarded and recomputed. This is safest for read-only or idempotent tools: side effects from the real call cannot generally be undone.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
pytest
```

Optional extras:

```bash
pip install -e '.[openai]'      # Async OpenAI-compatible client
pip install -e '.[benchmark]'   # matplotlib charts
```

## Run a real benchmark

### Real read-only tool benchmark (no model endpoint required)

```bash
python benchmarks/benchmark_real_tools.py \
  --iterations 10 \
  --output benchmarks/results/real_tool_benchmark.json
```

This runs real `git` and `find` subprocesses in the current checkout, measures wall time without injecting delay, and compares sequential tool execution with tool execution overlapped with an exact-output cache lookup. The cache is primed from a previous **real command result**. This is a tool-only replay upper bound, not an end-to-end agent or learned-prediction benchmark. Raw samples, command arguments, output hashes, and environment details are written to JSON; a Markdown summary is written beside it.

A run captured in this repository is available at [`benchmarks/results/real_tool_benchmark_2026-12-13.md`](benchmarks/results/real_tool_benchmark_2026-12-13.md), with raw measurements in the paired JSON file. Timings are environment-specific and should be regenerated on the machine being evaluated.

### Full live-model benchmark

To measure target and world-model calls together with real tool execution, configure an OpenAI-compatible endpoint (such as local vLLM) and run:

```bash
pip install -e '.[openai]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/run_agent_benchmark.py --steps 10
```

The script runs real model requests and a fixed allowlist of read-only repository commands in sequential and STE modes. It writes one JSON trace with per-step timing and verification results. The benchmark is deliberately opt-in because it requires a running endpoint and may incur inference cost. No endpoint was assumed or called to produce the checked-in tool-only report.

Benchmark methods, limitations, and reporting expectations are documented in [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

## Minimal runtime example

```python
import asyncio
from spec_agent import SpeculativeAgentEngine
from spec_agent.tools import SubprocessTool
from spec_agent.tools.output_cache import ObservedOutputCache

async def target(history):
    if history and history[-1].get("role") == "tool":
        return {"content": "I received the command output."}
    return {"tool": "git_head", "args": {}}

async def main():
    tool = SubprocessTool(
        {"git_head": lambda _args: ("git", "rev-parse", "HEAD")},
        cwd=".",
    )
    # In an application, predictions come from a world model or a cache of
    # prior real observations. An empty cache deliberately fails closed.
    predictor = ObservedOutputCache()
    call_history = [{"role": "user", "content": "Inspect the current revision."}]
    from spec_agent.core.engine import ToolCall
    call = ToolCall("git_head", {})
    predictor.observe(call, await tool(call))

    engine = SpeculativeAgentEngine(target, predictor, verification_mode="exact")
    history, elapsed, verified = await engine.execute_step_speculative(call_history, tool)
    print(f"verified={verified}, elapsed={elapsed:.3f}s, answer={history[-1]['content']}")

asyncio.run(main())
```

The sample uses a prior real command response to make the prediction source explicit. For learned prediction, use `OpenAICompatibleWorldModel` or provide an async callable `(tool_call, history) -> str`. Any prediction remains untrusted until verified.

## Verification and rollback

- **`exact`**: strings are byte-for-byte equal.
- **`json`**: parsed JSON values compare recursively, including type distinctions; this is not JSON Schema validation.
- **`prefix`**: the predicted string is a prefix of the actual string. This is permissive and does not imply identical target inputs.
- **`semantic`**: requires an application-supplied comparator and fails closed when absent. A semantic match is not a proof of equivalent model context.

The history transaction deep-copies Python message state and enforces one-shot commit/rollback. For a miss, the engine restores the original history branch and invokes the target with the real tool output. Actual KV-cache transactions need provider-specific branch isolation, restore, cancellation, and concurrency tests; they are not implemented here.

## Latency model

Let `T_c` be tool-call generation time, `T_e` real tool latency, `T_s` world-model latency, and `T_r` target continuation latency. Ignoring orchestration overhead:

\[
T_{seq}=T_c+T_e+T_r,
\qquad
T_{hit}=T_c+\max(T_e,T_s+T_{r,hat})+T_v,
\]

where `T_v` is verification/commit overhead. A miss additionally pays for corrected reasoning:

\[
T_{miss}=T_c+\max(T_e,T_s+T_{r,hat})+T_v+T_r.
\]

These equations assume ideal overlap and omit queuing, resource contention, cancellation, and provider overhead. Under deterministic target inference and identical accepted inputs, one-step continuation equivalence follows; this is conditional, not an unconditional zero-degradation guarantee. Full definitions, derivations, assumptions, and the continuation-equivalence proof are in [`docs/FORMAL_MODEL.md`](docs/FORMAL_MODEL.md); implementation invariants have separate [short proofs](docs/PROOFS.md).

## Repository map

```text
src/spec_agent/
  core/       async runtime, verifier, history transaction manager
  models/     model protocols and OpenAI-compatible target/world adapters
  tools/      guarded subprocess tool and real-output replay cache
docs/         architecture, formal model/proofs, benchmark protocol
benchmarks/   real tool and opt-in live-model runners; plot utility
benchmarks/results/
              checked-in real tool trace (JSON) and readable summary
tests/        unit and real subprocess integration tests
```

## Development status

This is a research prototype, not production infrastructure. Before making performance claims, run the live benchmark on the intended deployment, report raw traces and tail latency, measure prediction accuracy and task quality, and account for miss cost and inference spend. See [architecture](docs/ARCHITECTURE.md), [benchmarking](docs/BENCHMARKING.md), and the [formal model](docs/FORMAL_MODEL.md).

Licensed under Apache-2.0; see [LICENSE](LICENSE).
