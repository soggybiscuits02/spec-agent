# spec-agent

**Speculative Tool Execution (STE) for asynchronous AI agents**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research_prototype-orange.svg)]()

`spec-agent` is an experimental runtime that overlaps a predicted tool response and a target model's next continuation with the real tool call. A verification gate accepts or rejects the prediction; misses are recomputed using the real output. A hit can reduce one agent's critical-path wait when prediction plus continuation completes before the tool. It does not imply that the GPU would otherwise be idle—serving systems may schedule other requests—or guarantee a task-level speedup.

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

This runs real `git`, `find`, and `pytest -q` subprocesses in the current checkout, measures wall time without injecting delay, and compares sequential tool execution with real tool execution overlapped with an exact-output cache lookup. The cache is primed from a previous **real command result**. The report distinguishes raw exact matches, exact matches after the opt-in successful-pytest duration projection, and a coarse outcome-count comparator (diagnostic only; not used by the runtime). The projection changes only a recognized passing summary's trailing duration; failure outputs and all other stdout/stderr remain untouched. This is a tool-only replay benchmark, not an end-to-end agent or learned-prediction benchmark. Raw samples, command arguments, output hashes, match counts, and environment details are written to JSON; a Markdown summary is written beside it.

A run captured in this repository is available at [`benchmarks/results/real_tool_benchmark_2026-12-13.md`](benchmarks/results/real_tool_benchmark_2026-12-13.md), with raw measurements in the paired JSON file. In that run, `pytest_suite` took 246.851 ms sequentially versus 247.672 ms with the cache lookup overlapped; raw output matched 6/10 times, while exact matching after duration-only canonicalization matched 10/10. The coarse outcome-only comparator also matched 10/10, but it is diagnostic only. The local metadata commands took about 1.9–2.4 ms. These ten-run medians have no confidence intervals, and the small differences should be treated as process noise, not a measured speedup. These figures demonstrate the fast-tool overhead and the effect of ignoring pytest duration text—not an end-to-end STE speedup. Timings are environment-specific and should be regenerated on the machine being evaluated.

### Full live-model benchmark

To measure target and world-model calls together with real tool execution, configure an OpenAI-compatible endpoint (such as local vLLM) and run:

```bash
pip install -e '.[openai]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/benchmark_live_model.py --steps 10
```

The script runs real model requests and a fixed allowlist of repository commands in sequential, always-speculative, and adaptive-gate modes. It includes `pytest` with bytecode and pytest-cache writes disabled and uses ASV to pass canonical states to both target branches. It writes per-step timing, routing, verification, and available provider-usage counters to JSON. The benchmark is deliberately opt-in because it requires a running endpoint and may incur inference cost. No endpoint was assumed or called to produce the checked-in tool-only report.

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
- **`semantic`**: requires an application-supplied comparator and fails closed when absent. It compares but does not canonicalize the target's observation, so a semantic match alone does not imply policy invariance.
- **`abstract` (ASV)**: requires an extractor returning `AbstractToolState(exit_code, schema_signature, semantic_payload)`. Both baseline and speculative branches pass the canonical serialized state—not the noisy raw output—to the target. Equal extracted states therefore produce identical target observation text, conditional on an identical prior history. The pytest example canonicalizes only a recognized successful summary's duration; it preserves all other output, and leaves nonzero-exit failures byte-for-byte unchanged. This is policy-input equivalence against the same canonicalized sequential pipeline, not equivalence to an older raw-output pipeline and not proof that the abstraction preserves task-relevant information or task quality.

The history transaction deep-copies Python message state and enforces one-shot commit/rollback. For a miss, the engine restores the original history branch and invokes the target with the real output (normalized through ASV when configured). Actual KV-cache transactions need provider-specific branch isolation, restore, cancellation, and concurrency tests; they are not implemented here.

Some serving engines may automatically reuse an identical token prefix, but that cache is server-managed and may be evicted or unavailable across replicas. The OpenAI-compatible adapters retain cached-prompt-token counters when the provider returns them. Such counters are diagnostic telemetry, not proof of a pinned fork point, hardware rollback, or `O(|O_real|)` correction cost. See the [formal cache discussion](docs/FORMAL_MODEL.md#6-prefix-caching-is-not-kv-rollback).

### Adaptive fast path

`AdaptiveSpeculationGate` estimates per-tool latency, predictor and continuation time, acceptance rate, rollback cost, verification time, and scheduling overhead. `execute_step_adaptive()` routes to the sequential path when estimated expected saving is non-positive or confidence is below the configured minimum. It returns `verified=None` when it bypasses speculation and records real telemetry for future decisions. The default cold-start profile skips known-fast repository commands; other tools use configurable estimates. These estimates are heuristics, not a universal `20ms`/`100ms` cutoff or statistical guarantee.

```python
from spec_agent import AdaptiveSpeculationGate, SpeculativeAgentEngine

gate = AdaptiveSpeculationGate(
    expected_tool_latencies_ms={"pytest_suite": 800.0},
    prediction_latency_ms=20.0,
    continuation_latency_ms=400.0,
)
engine = SpeculativeAgentEngine(target, world_model, adaptive_gate=gate)
history, elapsed, verified, decision = await engine.execute_step_adaptive(history, executor)
print(decision.reason, decision.expected_saving_ms, verified)
```

## Latency model

Let `T_c` be tool-call generation time, `T_e` real tool latency, `T_s` world-model latency, `T_r` target continuation latency, `T_v` verification/commit overhead, `T_oh` scheduling overhead, and `T_rb` extra corrective work on a miss. Define `A=max(T_e,T_s+T_{r,hat})`:

\[
T_{seq}=T_c+T_e+T_r,\qquad
T_{hit}=T_c+A+T_v+T_{oh},\qquad
T_{miss}=T_c+A+T_v+T_{oh}+T_{rb}.
\]

For fixed point estimates and acceptance probability `p`, the adaptive gate's break-even condition is

\[
T_e+T_r-A > T_v+T_{oh}+(1-p)T_{rb}.
\]

These equations assume ideal overlap and omit queuing, resource contention, cancellation, and provider overhead. Under deterministic target inference and identical accepted inputs, one-step continuation equivalence follows; this is conditional, not an unconditional zero-degradation guarantee. Full definitions, derivations, assumptions, and proofs are in [`docs/FORMAL_MODEL.md`](docs/FORMAL_MODEL.md); implementation invariants have separate [short proofs](docs/PROOFS.md).

## Repository map

```text
src/spec_agent/
  core/       async runtime, adaptive cost gate, verifier, history transactions
  models/     model protocols and OpenAI-compatible target/world adapters
  tools/      guarded subprocess, replay cache, and opt-in pytest canonicalizer
docs/         architecture, formal model/proofs, benchmark protocol
paper/        cautious LaTeX working draft; not submission-ready
benchmarks/   real tool and opt-in live-model runners; plot utility
benchmarks/results/
              checked-in real tool trace (JSON) and readable summary
tests/        unit and real subprocess integration tests
```

## Development status

This is a research prototype, not production infrastructure. Before making performance claims, run the live benchmark on the intended deployment, report raw traces and tail latency, measure prediction accuracy and task quality, and account for miss cost and inference spend. See [architecture](docs/ARCHITECTURE.md), [benchmarking](docs/BENCHMARKING.md), and the [formal model](docs/FORMAL_MODEL.md).

Licensed under Apache-2.0; see [LICENSE](LICENSE).
