# Documentation

Start at the [root README](../README.md). Then pick the smallest file that answers the question.

| If you need… | Read |
|---|---|
| To wire this into an existing agent | [`../setup.md`](../setup.md) (decision tree, named clients, STOP cases) |
| A paste block for Claude / Cursor / Aider | [`../SETUP_PROMPT.md`](../SETUP_PROMPT.md) |
| How the engine, proxy, and tools fit | [ARCHITECTURE.md](ARCHITECTURE.md) |
| How to run and report benchmarks | [BENCHMARKING.md](BENCHMARKING.md) |
| Timing model and verification assumptions | [FORMAL_MODEL.md](FORMAL_MODEL.md) |
| Control-flow lemmas (Python runtime) | [PROOFS.md](PROOFS.md) |
| Continuation STE vs SWAN / speculative decoding | [THEORY.md](THEORY.md) |
| Proxy product shape and limits | [TRANSPARENT_PROXY_PLAN.md](TRANSPARENT_PROXY_PLAN.md) |
| What is not done | [ROADMAP_V5.md](ROADMAP_V5.md) |
| Paper draft (not submission-ready) | [`../paper/README.md`](../paper/README.md) |

## Products (do not mix them)

1. **`spec-agent wrap` / `serve`** — loopback HTTP proxy. Observes Chat Completions / Messages. Does **not** run tools and does **not** call `SpeculativeAgentEngine`.
2. **`spec-agent mcp-wrap`** — stdio JSON-RPC relay. Learns tool outcomes. Does **not** prefetch continuations.
3. **`SpeculativeAgentEngine`** — in-process library for a Python tool loop you already own.
4. **`SpecAgentHTTPServer`** — authenticated loopback `POST /v1/step` to the engine. Not an OpenAI base URL.

## Claims

Exact-match continuation STE can match the sequential continuation law (see THEORY.md Theorem 1). JSON/prefix/semantic hits without a joint canonicalizer do not (Theorem 2). Call-prefetch with extra tool execution is SWAN/SPORK, not this repo (Theorem 5). Checked-in numbers are one unpaired OpenRouter trace plus synthetic ablations; they are not a SWE-bench or cost result.
