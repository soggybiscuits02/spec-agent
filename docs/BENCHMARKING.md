# Benchmarking Protocol

## Included measurements

### Real tool-only replay benchmark

```bash
pip install -e '.[test]'
python benchmarks/benchmark_real_tools.py \
  --iterations 10 \
  --output benchmarks/results/real_tool_benchmark.json
```

The harness executes real `git`, `find`, and pytest subprocess commands against the chosen repository. The pytest command disables Python bytecode writes and pytest's cache provider. It reports sequential tool execution and real tool execution overlapped with a cache lookup primed by one actual run. The report separates raw exact matches, exact matches after duration-only canonicalization of a recognized successful pytest summary, and a coarse outcome-count comparator for diagnostics. Failure outputs and all other output are left unchanged by the canonicalizer. This is an optimistic replay baseline—not a learned world model. Target-model calls and reasoning are excluded; no end-to-end speedup is claimed.

The checked-in report in `benchmarks/results/` is a snapshot from one execution environment. It is useful as an executable example, not a stable performance claim. Re-run it on the target machine and preserve raw JSON for comparisons.

### Full live-model agent benchmark

The live benchmark requires an OpenAI-compatible endpoint (for example a local vLLM server), the test extra, and real target/world models:

```bash
pip install -e '.[openai,test]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/benchmark_live_model.py --steps 10
```

The browser preview host is irrelevant for a local CLI benchmark; `localhost` above is the Python process's own configured endpoint. The runner also accepts `OPENAI_API_BASE`, `OPENAI_API_KEY`, `TARGET_MODEL`, and `SPEC_MODEL` as aliases. Use an endpoint and credentials you are authorized to use; the benchmark may incur inference cost. The script uses real model requests and registered repository commands (`git`, `find`, `sed`, and pytest), runs sequential, always-speculative, and adaptive-gate traces, and records model names, per-step times, gate routes, verification outcomes, and provider usage counters where available. Cached-token counters are diagnostic only: they do not prove a specific prefix was reused or establish KV rollback complexity. It does not invent missing measurements. The live agent runner uses ASV: for a recognized successful pytest summary, it serializes the subprocess output after removing only the summary duration; on failures it preserves the complete raw output in the state payload. Equal canonical states give both target branches the same observation, but a 10/10 replay match does not establish general prediction accuracy or task-quality equivalence. The agent benchmark is not run by the repository tests because it needs a live endpoint and may incur cost.

## Reporting requirements

For a research or release claim, publish the exact commit, host/GPU/CPU, Python and provider versions, model identifiers, decode settings, tool trace, warmup policy, number of trials, raw samples, prediction accuracy, p50/p95/p99, failures, and task-quality checks. Include miss overhead and resource/cost overhead. Do not present replay-cache measurements as learned-model performance or a single local trace as a general speedup.
