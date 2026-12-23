# Speculative Tool Execution

**Predict the next observation, start the model continuation early, and keep it only when the real tool result verifies.** The harness still runs every tool. On a miss, the runtime discards the candidate and continues from the real observation.

> **Experimental v0.4.0.** Not production. Not an internet-facing proxy. Local cancellation is not proof the provider stopped billing. Named-client compatibility is not claimed.

[![CI](https://github.com/soggybiscuits02/spec-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/soggybiscuits02/spec-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

```text
real tool call ───────────────► actual observation ────────┐
      │                                                    │
      └─ predict observation ─► speculative continuation  │
                                             │             │
                                      verify exact state ◄─┘
                                        /          \
                                     match          miss
                                       │              │
                               serve candidate   cancel + correct
```

**This is continuation speculation** (overlap the *next model call* with a tool that already ran). It is not speculative decoding, and it is not SWAN/SPORK call-prefetch. See [docs/THEORY.md](docs/THEORY.md).

## Use it

Do **not** `pip install spec-agent` — that is a different PyPI project. This distribution is `spec-agent-ste`; the import is `spec_agent`; the CLI is `spec-agent`.

```bash
git clone https://github.com/soggybiscuits02/spec-agent.git
cd spec-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
spec-agent doctor --workspace .
python -m pytest -q
python examples/quickstart_wrap.py
```

Pin a commit for anything that is not a checkout:

```bash
python -m pip install "spec-agent-ste @ git+https://github.com/soggybiscuits02/spec-agent.git@<reviewed-commit>"
```

### Wrap an existing OpenAI-compatible agent

The client must honor `OPENAI_BASE_URL` (or pass `--base-url-env`) **and** send tool results back on the next Chat Completions request. Keep the API key where the client already reads it.

```bash
export OPENAI_API_KEY="..."    # from your secret manager, not git
spec-agent wrap \
  --protocol openai \
  --upstream https://api.openai.com/v1 \
  --workspace "$PWD" \
  --summary \
  -- python -m your_agent
```

Anthropic Messages: `--protocol anthropic --upstream https://api.anthropic.com` and a client that honors `ANTHROPIC_BASE_URL`.

**Success is not a speedup claim.** Pass-through still works, then `--summary` shows `hits > 0` on a **second identical read-only tool** with an unchanged Git workspace. First call is always a miss. If hits stay 0, the harness is not on a documented surface — stop. Full decision tree, IDEs, LangGraph, MCP, Windows, rollback: **[setup.md](setup.md)**. Paste **[SETUP_PROMPT.md](SETUP_PROMPT.md)** into Claude, Cursor, or Aider.

## One live-model trace

One OpenRouter run (`upstage/solar-mini-4-5`, 8 steps, real pytest):

| Mode | Next-turn TTFT | Notes |
|---|---:|---|
| Passthrough | 682 ms (upper-middle of n=8) | unpaired |
| Speculative | 414 ms (upper-middle of n=8) | **1.65× vs that passthrough sample** |
| Verified hits (n=4) | 2.38 ms mean | candidate already ready |
| Miss (n=1) | 557 ms | one sample; not a tax estimate |

**Unpaired, one machine, cancelled-branch token cost unknown.** The harness overrode the prompt, ran `tests/test_proxy_speculation.py` instead of the full suite, and injected a temporary failing test. Raw files: [markdown](benchmarks/results/live_proxy_openrouter_2026-12-15.md), [JSON](benchmarks/results/live_proxy_openrouter_2026-12-15.json). Do not quote hit-only 368× as speedup.

```bash
export OPENAI_API_KEY="<from-your-secret-manager>"
python benchmarks/benchmark_proxy_live.py \
  --endpoint https://openrouter.ai/api/v1 \
  --model upstage/solar-mini-4-5 \
  --steps 8 --mode both
```

That command is **not** an exact reproduction of the modified workload above.

The local `examples/quickstart_wrap.py` demo uses an exact replay predictor and a **300 ms mock** continuation so you can see a hit vs miss without an API key. It is not a model benchmark.

## Documentation

Index: **[docs/README.md](docs/README.md)**.

| Doc | What it is |
|---|---|
| [setup.md](setup.md) | Every integration scenario, including STOP |
| [SETUP_PROMPT.md](SETUP_PROMPT.md) | Paste block for a coding agent |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine / tools / adapters |
| [docs/BENCHMARKING.md](docs/BENCHMARKING.md) | How to measure and what not to claim |
| [docs/THEORY.md](docs/THEORY.md) | Losslessness, JSON/prefix lossiness, vs SWAN |
| [docs/FORMAL_MODEL.md](docs/FORMAL_MODEL.md) | Timing model |
| [docs/PROOFS.md](docs/PROOFS.md) | Runtime lemmas |
| [docs/TRANSPARENT_PROXY_PLAN.md](docs/TRANSPARENT_PROXY_PLAN.md) | Proxy scope |
| [docs/ROADMAP_V5.md](docs/ROADMAP_V5.md) | What is not done |
| [paper/README.md](paper/README.md) | Working LaTeX draft, not a submission |

`wrap` / `serve` do not call `SpeculativeAgentEngine`. `mcp-wrap` learns MCP `tools/call` results and does not prefetch. In-process engine users can share a `TurnSpeculationController` verifier; that still does not merge the products. Native OpenAI tool schemas are an engine-adapter option (`OpenAICompatibleTarget(..., tools=schemas)`), not something wrap injects.

## Boundaries

- Exact verification is the lossless hit path. JSON, prefix, and semantic modes can accept unequal strings; the hit commit currently keeps the prediction string ([Theorem 2](docs/THEORY.md)).
- Mutating tools are not reversible. Do not mark them early-dispatch or parallel-safe.
- Predictor state (tool names, args, outputs) lives **outside** the workspace by default. Do not commit it.
- No KV-cache rollback, no SWE-bench, no representative cost/quality result.

`python -m pytest -q` before a PR. Issues welcome.
