# Benchmarking Protocol

## Experimental counterfactual test-summary demo

```bash
python benchmarks/benchmark_bugfix_transition.py
```

This runs real pytest subprocesses against a temporary five-test project through local HTTP/SSE proxies. It compares a synthesis-disabled baseline (full pass output forwarded after the ordinary replay miss) with an explicitly opted-in clean-summary/counterfactual path, including a fixed mock-upstream prefetch and verified summary hit. It also executes a second fail/fix transition whose passing run emits a pytest warning; the strict projection refuses that output and the proxy falls back with the warning-bearing result intact. The trace checks a subsequent t+2 scoped history rewrite. Its snapshot is `benchmarks/results/bugfix_transition_2026-12-13.json`.

This is one constructed mechanism trace, not a predictive hit-rate or quality estimate. The mock upstream is not a live model, and the reported local request wall time is not TTFT or end-to-end latency. The accepted candidate represents the explicitly configured summary observation, not equality with full pytest output. A candidate-summary match and an end-to-end model continuation splice are separate claims. Parsers abstain on unsupported or ambiguous footer formats.

## Included measurements

### Local end-to-end mechanism demo

```bash
python examples/quickstart_wrap.py
```

This runs a local mock OpenAI-compatible target through the actual proxy and executes real `pytest -q` commands. The predictor is a deterministic exact-output replay baseline, and the third tool run injects a failing test to exercise mismatch correction. It reports only the observed local timings; it is intentionally not described as live-model or predictor-quality evidence.

### Real tool-only replay benchmark

```bash
pip install -e '.[test]'
python benchmarks/benchmark_real_tools.py \
  --iterations 10 \
  --output benchmarks/results/real_tool_benchmark.json
```

The harness executes real `git`, `find`, and pytest subprocess commands against the chosen repository. The pytest command disables Python bytecode writes and pytest's cache provider. It reports sequential tool execution and real tool execution overlapped with a cache lookup primed by one actual run. The report separates raw exact matches, exact matches after duration-only canonicalization of a recognized successful pytest summary, and a coarse outcome-count comparator for diagnostics. Failure outputs and all other output are left unchanged by the canonicalizer. This is an optimistic replay baseline—not a learned world model. Target-model calls and reasoning are excluded; no end-to-end speedup is claimed.

The checked-in report in `benchmarks/results/` is a snapshot from one execution environment. It is useful as an executable example, not a stable performance claim. Re-run it on the target machine and preserve raw JSON for comparisons.

### Deterministic localhost proxy ablation (no live model)

```bash
python benchmarks/benchmark_ablation.py --stable-turns 8 --volatile-turns 6 --bimodal-turns 12
```

This runner drives real loopback HTTP/SSE traffic through the proxy under `full`, `no_asv`, `no_gate`, and `no_rewrite` configurations. The deterministic trace combines a warm pytest-like output whose duration varies but whose canonical summary is stable, and a warm git-diff-like output with many distinct outcomes. It writes a Markdown report and paired JSON under `benchmarks/results/`. It measures hit rates by tool class, wasted speculative branches, and exact upstream input-prefix identity on the t+2 follow-up after accepted splices. A second alternating PASS/FAIL_A fixture compares K=1 and K=2, reporting hit-rate recovery and losing-sibling branches charged. It does **not** measure live-LLM latency, provider-side cancellation, KV-cache reuse, or speedups. The adaptive condition uses a fixed cost profile so loopback timing does not alter routing; the same episode miss budget applies to each condition. The `no_gate` condition bypasses the adaptive decision while retaining that miss budget, so volatile predictions can waste branches until lockout.

### Full live-model agent benchmark

The live benchmark requires an OpenAI-compatible endpoint (for example a local vLLM server), the test extra, and real target/world models:

```bash
pip install -e '.[openai,test]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/benchmark_pipeline.py --steps 10 --branches 1
```

The browser preview host is irrelevant for a local CLI benchmark; `localhost` above is the Python process's own configured endpoint. The runner also accepts `OPENAI_API_BASE`, `OPENAI_API_KEY`, `TARGET_MODEL`, and `SPEC_MODEL` as aliases. Use an endpoint and credentials you are authorized to use; the benchmark may incur inference cost. The script uses real model requests and registered repository commands (`git`, `find`, `sed`, and pytest), runs sequential, preemptive-speculative, and adaptive-gate traces, and streams target requests by default. It records model names, per-step times, gate routes, verification outcomes, local cancellation timing, TTFT/chunk counts, branch count, provider usage counters where available, and rolling Brier/surprise plus selected-hit/Cantelli diagnostics. Pass `--calibration-state PATH` to persist only these score records and fallback counters in a private atomic JSON file bound to the current Git workspace fingerprint; a changed digest invalidates the saved audit window. Calibration figures are descriptive; the Wilson-vs-Cantelli fallback uses repeated sliding-window looks and is not a calibration proof or distribution-shift guarantee. The speculative run marks the repository tools read-only for early first-turn dispatch; the integrity check detects changes after execution and does not undo them. Use `--disable-streaming` for endpoints that do not support SSE. `--branches K` is a concurrency cap; the OpenAI-compatible world model requests a JSON outcome tree when K>1. Those model-reported probabilities are not calibrated. The adaptive gate enumerates width only when the world model exposes a posterior provider (for example, `BayesianOutcomeModel`) and caller compute estimates are configured; this runner's LLM world model has no such posterior provider, so its adaptive route remains one branch. Its forecasts can be scored by Brier/surprise, but they carry no concentration for Cantelli-bound auditing. Local asyncio task cancellation is not proof of provider-side cancellation. `--include-stream-usage` requests a final usage event where supported, but a cancelled stream may not receive it; chunk counts and TTFT are not exact token accounting. Cached-token counters are diagnostic only: they do not prove a specific prefix was reused or establish KV rollback complexity. It does not invent missing measurements. The live agent runner uses ASV: for a recognized successful pytest summary, it serializes the subprocess output after removing only the summary duration; on failures it preserves the complete raw output in the state payload. Equal canonical states give both target branches the same observation, but a 10/10 replay match does not establish general prediction accuracy or task-quality equivalence. The agent benchmark is not run by the repository tests because it needs a live endpoint and may incur cost. `tests/test_streaming_abort.py` is a separate localhost socket integration test: it drives the adapter's stream-close path, observes the test server receive EOF mid-stream, verifies a corrected continuation follows, and exercises configured HTTP snapshot/abort/restore control-plane requests on the same local server. It uses a minimal test transport implementing the adapter's async stream interface—not the official OpenAI SDK or an inference server—so it proves local socket teardown and request delivery for this code path, not that vLLM/SGLang aborts GPU work, releases KV slots, or changes billing.

The live proxy benchmark emits `proof_metrics` fields for mean hit-associated TTFT, descriptive passthrough/speculative step-speedup ratios (`step_speedup_p50` from the report's upper-middle ordered sample for even-sized groups, `step_speedup_mean` from means), `hit_only_step_speedup` (passthrough next-turn mean divided by verified-hit next-turn mean), and miss-tax percentage when the corresponding samples exist. Each stats block also includes `samples_ms` in recording order so means and medians can be audited. These ratios are unpaired, endpoint/model-dependent observations, not causal estimates. `token_overhead_ratio` is currently `null`: the proxy does not expose complete provider usage for canceled and losing speculative branches, so caller-visible usage alone would undercount cost. Do not fill this field by assuming hidden branches used zero tokens. One single-run OpenRouter trace using a temporary prompt/workload/failure-injection harness is recorded at `benchmarks/results/live_proxy_openrouter_2026-12-15.md` with raw samples in the paired JSON file; it is a descriptive artifact, not a representative speedup claim.

## Reporting requirements

For a research or release claim, publish the exact commit, host/GPU/CPU, Python and provider versions, model identifiers, decode settings, tool trace, warmup policy, number of trials, raw samples, prediction accuracy, p50/p95/p99, failures, and task-quality checks. Include miss overhead and resource/cost overhead. Do not present replay-cache measurements as learned-model performance or a single local trace as a general speedup.
