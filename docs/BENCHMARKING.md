# Benchmarking Protocol

## Included measurements

### Real tool-only replay benchmark

```bash
pip install -e .
python benchmarks/benchmark_real_tools.py \
  --iterations 10 \
  --output benchmarks/results/real_tool_benchmark.json
```

The harness executes real, read-only subprocess commands against the chosen repository. It reports raw per-command summaries for sequential tool execution and real tool execution overlapped with an exact-output cache lookup. The cache is warmed from one actual run, so this is an optimistic replay baseline—not a learned world model. Target-model calls and reasoning are excluded; no end-to-end speedup is claimed.

The checked-in report in `benchmarks/results/` is a snapshot from one execution environment. It is useful as an executable example, not a stable performance claim. Re-run it on the target machine and preserve raw JSON for comparisons.

### Full live-model agent benchmark

The live benchmark requires an OpenAI-compatible endpoint (for example a local vLLM server) and real target/world models:

```bash
pip install -e '.[openai]'
export SPEC_AGENT_BASE_URL=http://localhost:8000/v1
export SPEC_AGENT_API_KEY=EMPTY
export SPEC_AGENT_TARGET_MODEL=your-target-model
export SPEC_AGENT_WORLD_MODEL=your-world-model
python benchmarks/run_agent_benchmark.py --steps 10
```

The browser preview host is irrelevant for a local CLI benchmark; `localhost` above is the Python process's own configured endpoint. Use actual provider endpoint configuration. The script uses real model requests and registered read-only repository commands, runs baseline and STE traces, and records model names, per-step times, and hit counts. It does not invent missing measurements. The agent benchmark is not run by the repository tests because it needs a live endpoint and may incur cost.

## Reporting requirements

For a research or release claim, publish the exact commit, host/GPU/CPU, Python and provider versions, model identifiers, decode settings, tool trace, warmup policy, number of trials, raw samples, prediction accuracy, p50/p95/p99, failures, and task-quality checks. Include miss overhead and resource/cost overhead. Do not present replay-cache measurements as learned-model performance or a single local trace as a general speedup.
