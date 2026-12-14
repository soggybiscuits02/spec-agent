# spec-agent

**Speculative Tool Execution (STE) for asynchronous AI agents**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-research_prototype-orange.svg)]()

`spec-agent` is an experimental runtime that races real tool execution against one or more predicted observations. Candidate continuations are launched only after predictions exist; once the real observation is available, losing local tasks are cancelled and the matching branch is retained, or corrected reasoning runs on the real result. Local asyncio cancellation does not prove provider-side inference stopped. A verified hit can reduce critical-path wait in favorable conditions; this does not imply that the GPU would otherwise be idle or guarantee task-level speedup.

> **Honest scope:** this repository includes real subprocess benchmarks and an opt-in live-model pipeline runner. There are no sleep-based performance demos or claimed SWE-bench results. The checked-in trace is a tool-only measurement from one environment. An experimental Dirichlet-categorical predictor learns from actual observations only when supplied a caller-defined file fingerprint; the warm exact-output cache is separate. The runtime snapshots Python history; it does not implement automatic provider KV-cache rollback or engine-integrated transactional filesystem rollback. Optional generic control-plane hooks send caller-configured save/abort/restore requests, and tool helpers can check Git-visible read-only integrity or run a disposable workspace copy; neither is a provider guarantee or an OS security sandbox.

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

## Experimental safety and backend hooks

`SubprocessTool(..., read_only_tools={...})` hashes tracked and non-ignored untracked Git-visible files before and after declared read-only commands. It raises `ReadOnlyViolationError` after detecting a change; it does not prevent the write or undo it. Cache/build paths are excluded by default and may be customized with `WorkspaceIntegrityGuard`.

`WorkspaceSandbox(root)` creates a disposable copy, discards it on exit by default, and only synchronizes file changes when `sandbox.publish()` is called explicitly. `IsolatedToolRunner` provides the same behavior for registered subprocess builders; names in `publish_on_success` sync changes after an exit-code-zero command. This file sync is not a Git commit and is not globally atomic. The sandbox excludes `.git`, configured ephemeral paths, and unsafe symlinks; processes still run as the caller and are not isolated from the network, home directory, or other OS resources.

For `execute_step_speculative` and `execute_step_adaptive`, an `OpenAICompatibleTarget` can dispatch early when streaming is enabled and the executor exposes `early_dispatch_safe_tools` (`SubprocessTool` derives this from read-only declarations; `IsolatedToolRunner` requires an explicit allowlist and rejects early-safe tools configured to publish). It waits for a structurally closed, valid top-level argument object, starts eligible work while the first-turn stream tail arrives, and validates the fully parsed final call before using its result. Adaptive mode still routes through the configured `AdaptiveSpeculationGate`; if it chooses sequential execution, the preflight is cancelled and the ordinary tool call runs. `IsolatedToolRunner` uses a disposable workspace copy, so stream-tail rejection cannot publish its file changes to the source workspace. Pending tasks are cancelled on invalid or mismatched tails; cancellation cannot undo completed operations outside the workspace or guarantee provider work stopped.

`EpisodeBudgetController` can be passed to `SpeculativeAgentEngine(episode_budget_controller=...)` to latch adaptive routing into sequential mode after configured miss, branch, token-reservation, or cumulative miss wall-clock thresholds. A token budget fails closed unless the target adapter declares `max_completion_tokens`; `OpenAICompatibleTarget` sends this cap on its completion requests. Reservations are conservative and are not refunded. They bound candidate completion work only when the adapter enforces the cap, not provider billing or post-cancel work. See [runtime invariants](docs/PROOFS.md#lemma-10--episode-reservations-bound-adapter-enforced-speculative-completion-work).

### Local HTTP gateway

`SpecAgentHTTPServer` provides authenticated `GET /v1/health`, `GET /v1/budget`, and `POST /v1/step` routes. It binds to `127.0.0.1` by default, requires a bearer token on every route, rejects oversized bodies before reading them, and returns `429` when the configured step semaphore is full. It is a small local gateway, not a production internet-facing server: it has no TLS, and errors are sanitized. It is **not** an upstream `base_url` proxy. The separate OpenAI Chat Completions proxy below is a pass-through and does not call the agent engine.

```python
from spec_agent.server import SpecAgentHTTPServer

app = SpecAgentHTTPServer(
    engine,
    tool_executor,
    bearer_token="read-this-from-a-secret-store",
    host="127.0.0.1",
    port=8765,
)
await app.start()
# Keep the owning asyncio task alive; call await app.close() during shutdown.
```

Send `POST /v1/step` JSON such as `{"history": [{"role":"user","content":"..."}], "mode":"adaptive"}`. The `mode` may be `adaptive`, `speculative`, or `sequential`. Step responses include updated history, elapsed time, verification, gate decision (adaptive mode), engine telemetry, and budget metrics when configured. Do not bind to a non-loopback interface without a separately reviewed network security layer.

### OpenAI / Anthropic messages proxy (experimental turn-ahead)

After installing the package, run:

```bash
spec-agent serve --upstream https://api.openai.com/v1 --port 8787
# In another shell, for a client that honors OPENAI_BASE_URL:
export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
my-existing-agent
```

Launch a compatible command with a temporary override. For Anthropic Messages, for example:

```bash
spec-agent wrap --protocol anthropic --upstream https://api.anthropic.com/v1 -- claude
# Or set both base-URL variables for a client whose protocol is selected at runtime:
spec-agent wrap --protocol auto --upstream https://provider.example/v1 -- my-agent
```

The loopback HTTP/1.1 proxy supports `POST /v1/chat/completions`, `/v1/messages`, and stateless `/v1/responses` (also without the `/v1` prefix). OpenAI Responses requests containing server-managed continuation state such as `previous_response_id` or `conversation` are pass-through-only. The proxy passively observes single and bounded parallel tool calls; parallel prefetch requires every tool name to be explicitly allowlisted, and at most one joint candidate is launched. It never executes tools. Candidate reuse requires exact protocol/path, request envelope and headers, preceding input prefix, ordered tool-call IDs, and all canonical results. A bounded LRU records accepted outputs and rewrites a later historical result batch atomically only when its credential/protocol/ID/prefix scope matches. This does not rewrite harness-local memory or guarantee provider KV-cache reuse.

Output matching uses conservative canonicalizers: the existing pytest summary-duration projection plus pass-only `unittest` and Cargo test projections. The latter require a recognized successful summary and explicit zero exit status; failures, warnings, nonzero exits, and unknown shapes are preserved verbatim. Responses historical `function_call_output` items are rewritten only for an exact preceding `input` prefix and matching call IDs. Anthropic support is intentionally narrow: one client-managed `tool_use` turn, matching `tool_result` string content, and recognized Messages JSON/SSE event shapes. Other tools, blocks, protocols, or malformed events pass through without speculation.

Speculation is process-local and bounded by pending-turn, rewrite-LRU, concurrent-prefetch, response-buffer, completion-token, and configurable prefetch-TTL limits (`--prefetch-ttl-ms`). Candidate errors or misses before response headers are committed fall back to the real upstream; after candidate bytes are sent, HTTP cannot transparently switch responses, so a later stream failure closes the client stream. It can add provider inference/token usage; local cancellation does not prove remote inference or billing stopped. `serve` and `wrap` accept repeatable `--parallel-safe-tool NAME` and `--max-parallel-tools` (default 4); the allowlist is empty by default. Supplying `--workspace PATH` enables workspace-fingerprinted persistent observations, shared with `mcp-wrap` when both use the same state file. Use `wrap --workspace PATH --state-path PATH` to select the private state file; `wrap` exports its resolved location as `SPEC_AGENT_STATE_PATH`, which `mcp-wrap` uses by default when inherited. Cross-process updates are protected by a private `.lock` file and atomically merge only per-observation deltas for the matching workspace fingerprint. `--bayesian-state-file` remains an alias for `--state-path`. `wrap --protocol openai|anthropic|auto` sets the corresponding Base URL variables; `--summary` prints aggregate proxy counters to stderr. `spec-agent mcp-wrap -- SERVER` relays MCP JSON-RPC stdio unchanged and observes correlated `tools/call` responses; it is not a tool authorization layer or a continuation-prefetch mechanism. No general speedup or named Codex/Claude/Cursor compatibility claim is established. Keep API keys in the child environment; credentials are forwarded only to the explicitly configured upstream and are not logged. See the [transparent-proxy plan](docs/TRANSPARENT_PROXY_PLAN.md) for scope and limitations.

`CalibrationAuditor` reports rolling multiclass Brier score, clipped surprise, and empirical selected-hit rate versus any supplied Cantelli bound. After a configurable minimum window it can make the adaptive router abstain for a tool/context when a Wilson lower bound on recent hits remains below the mean supplied lower bound. Optional `persistence_path` plus a `workspace_fingerprint` callback stores score records (not raw outcomes) in private atomic JSON and discards stale metrics when the digest changes. This is an operational guardrail using repeated sliding-window checks, not a proof of calibration or a statistically valid distribution-shift detector. `BayesianOutcomeModel` already offers separate opt-in atomic persistence for posterior counts keyed by context fingerprint.

For supported deployments, `HttpBackendLifecycleHook` can POST a generic snapshot, abort, and restore contract to configured local control-plane endpoints. `OpenAICompatibleTarget(..., backend_lifecycle_hook=...)` sends an abort request when a streamed task is cancelled and a request ID was exposed by the stream (default extraction uses the chunk `id`; configure `request_id_extractor` if the backend uses a different identifier). Snapshot/restore are explicit caller operations. HTTP success proves only endpoint acknowledgement, not that GPU work stopped or KV state was restored; validate endpoint semantics for each server/version. See [`docs/ROADMAP_V5.md`](docs/ROADMAP_V5.md) for remaining integration gates.

## Run a real benchmark

### Real read-only tool benchmark (no model endpoint required)

```bash
python benchmarks/benchmark_real_tools.py \
  --iterations 10 \
  --output benchmarks/results/real_tool_benchmark.json
```

This runs real `git`, `find`, and `pytest -q` subprocesses in the current checkout, measures wall time without injecting delay, and compares sequential tool execution with real tool execution overlapped with an exact-output cache lookup. The cache is primed from a previous **real command result**. The report distinguishes raw exact matches, exact matches after the opt-in successful-pytest duration projection, and a coarse outcome-count comparator (diagnostic only; not used by the runtime). The projection changes only a recognized passing summary's trailing duration; failure outputs and all other stdout/stderr remain untouched. This is a tool-only replay benchmark, not an end-to-end agent or learned-prediction benchmark. Raw samples, command arguments, output hashes, match counts, and environment details are written to JSON; a Markdown summary is written beside it.

A run captured in this repository is available at [`benchmarks/results/real_tool_benchmark_2026-12-13.md`](benchmarks/results/real_tool_benchmark_2026-12-13.md), with raw measurements in the paired JSON file. In that run, `pytest_suite` took 246.851 ms sequentially versus 247.672 ms with the cache lookup overlapped; raw output matched 6/10 times, while exact matching after duration-only canonicalization matched 10/10. The coarse outcome-only comparator also matched 10/10, but it is diagnostic only. The local metadata commands took about 1.9–2.4 ms. These ten-run medians have no confidence intervals, and the small differences should be treated as process noise, not a measured speedup. These figures demonstrate the fast-tool overhead and the effect of ignoring pytest duration text—not an end-to-end STE speedup. Timings are environment-specific and should be regenerated on the machine being evaluated.

### Deterministic localhost proxy ablation (no live model)

Run `python benchmarks/benchmark_ablation.py` to exercise the four proxy configurations over real loopback HTTP/SSE traffic. The trace includes duration-varying but canonically stable pytest-like results and high-entropy git-diff-like results. Its checked-in [`report`](benchmarks/results/ablation_2026-12-13.md) measures protocol hits, wasted branches, and exact upstream prefix identity on t+2 follow-ups after accepted splices. It is a controlled protocol experiment—not a live-LLM latency, provider cancellation, or speedup measurement. See [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md#deterministic-localhost-proxy-ablation-no-live-model) for details.

### Full live-model benchmark

To measure target and world-model calls together with real tool execution, configure an OpenAI-compatible endpoint (such as local vLLM) and run:

```bash
pip install -e '.[openai]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/benchmark_pipeline.py --steps 10 --branches 1
```

The runner makes real model requests and runs a fixed allowlist of repository commands in sequential, preemptive-speculative, and adaptive-gate modes. It includes `pytest` with bytecode and pytest-cache writes disabled and uses ASV to pass canonical states to both target branches. The target streams by default and the report records per-step timing, verification, branch count, local cancellation duration, time-to-first-token/chunk counts, model usage where exposed, and adaptive routing. Use `--disable-streaming` for compatibility. `--include-stream-usage` requests a final usage chunk when supported; a cancelled stream may close before it arrives, so exact token counts can remain unavailable. `--branches K` (1–16) bounds concurrent outcomes; the OpenAI-compatible world model requests a JSON outcome list when K>1. Model-reported probabilities are uncalibrated suggestions, and every branch is verified against the real result. Adaptive width selection is enabled for a Bayesian predictor when the caller supplies per-branch compute-unit estimates; without them the gate caps adaptive routing at K=1. The current LLM-reported probabilities are not used as calibrated adaptive inputs. The benchmark is deliberately opt-in because it requires a running endpoint and may incur inference cost. No endpoint was assumed or called to produce the checked-in tool-only report.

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

### Online outcome predictor

`BayesianOutcomeModel` is an optional in-memory categorical predictor. It learns only from actual tool results observed by the engine, keyed by the registered tool call and a caller-supplied context fingerprint. For filesystem-dependent calls, `WorkspaceFingerprint` hashes the dependencies you declare; a changed fingerprint evicts the old outcome support for that call. A cold key or unsafe/unreadable dependency abstains. This is not an LLM world model, general predictor, or calibrated quality guarantee.

```python
from spec_agent import BayesianOutcomeModel, SpeculativeAgentEngine, WorkspaceFingerprint

fingerprint = WorkspaceFingerprint(
    ".",
    dependencies=lambda call: ["pyproject.toml", "src/spec_agent/core/engine.py"],
)
world_model = BayesianOutcomeModel(fingerprint, alpha=1.0)
engine = SpeculativeAgentEngine(
    target, world_model, max_speculative_branches=2,
)
```

Declare all relevant dependencies for each tool. Missing dependencies can create stale predictions; overly broad dependencies reduce useful cache reuse and make hashing expensive. For a Git-visible digest, use `GitWorkspaceFingerprint(root)` and optionally set `persistence_path=".spec_agent_cache/bayesian_state.json"`. That digest includes HEAD, tracked diffs, and non-ignored untracked file contents; ignored files and external process inputs are not captured, and tracked workspace edits invalidate prior predictions for the call. By default, the model stores output text in process memory. Optional JSON persistence is explicit, atomic, and written with restrictive file permissions; the state may contain sensitive arguments and outputs, so choose a private ignored path and retention policy. Concurrent processes merge pending deltas into the shared persisted snapshot and refresh newer snapshots when the state file changes; in-memory state is not pushed to other processes until its next read or write.

## Latency model

Let `T_c` be tool-call generation time, `T_e` real tool latency, `T_s` prediction latency, `T_r_hat` candidate continuation latency, `T_r` corrected continuation latency, `T_v` verification cost, and `T_oh` orchestration cost. Let `D=max(T_e,T_s)` and `C_eff` be local cancellation delay only if the candidate is still in flight when a mismatch is detected. Then

\[
T_{seq}=T_c+T_e+T_r,\quad
T_{hit}=T_c+\max(T_e,T_s+T_{r,hat})+T_v+T_{oh},
\]
\[
T_{miss}=T_c+D+C_{eff}+T_v+T_{oh}+T_r
\]

under the stage-model assumptions in [`docs/FORMAL_MODEL.md`](docs/FORMAL_MODEL.md). Preemption can avoid waiting for doomed local continuation work, but does not guarantee misses are no slower than sequential: prediction delay, verification overhead, contention, and provider-side continuation after cancellation can still cost time or money. A `K`-branch tree can increase hit coverage but also multiplies concurrent inference and cancellation cost; no speedup follows merely from increasing `K`.

These are conditional models, not an unconditional zero-degradation guarantee. Full derivations and assumptions are in [`docs/FORMAL_MODEL.md`](docs/FORMAL_MODEL.md); implementation invariants have separate [short proofs](docs/PROOFS.md).

## Repository map

```text
src/spec_agent/
  core/       async runtime, preemptive verification, bounded branches, Bayesian predictor, adaptive gate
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
