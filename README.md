# Speculative Tool Execution

**Predict the next observation, start the model continuation early, and keep it only when the real tool result verifies.** STE applies speculative execution at an agent's tool boundary: only the caller runs tools; the runtime verifies before reusing a candidate and falls back to the actual observation on a miss.

> **Status: experimental v0.4.0.** A single small live-model trace is reported below, but it is not production certification or representative performance evidence. Provider cancellation/accounting, compatibility with specific agent clients, live-model quality, and general end-to-end performance remain unestablished. Do not expose the proxy as an internet-facing service.

[![CI](https://github.com/soggybiscuits02/spec-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/soggybiscuits02/spec-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Put this in an existing harness:** paste [`SETUP_PROMPT.md`](SETUP_PROMPT.md) into Claude, Cursor, Aider, or any coding agent. Scenario-by-scenario instructions (wrap, serve, MCP, LangGraph, IDEs, STOP cases): [`setup.md`](setup.md).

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

## One live-model trace

> **One OpenRouter run** (`upstage/solar-mini-4-5`, 8 steps, real pytest subprocesses): passthrough next-turn TTFT upper-middle sample **682 ms** → speculative **414 ms** (**1.65×** by this report's upper-middle convention). Verified hits averaged **2.38 ms**; the single speculative miss was **557 ms**. **Unpaired, one small run; cancelled/losing-branch token cost is unknown.** This is descriptive, not a causal or representative speedup claim.

This trace required a temporary prompt override and a narrowed pytest target (`tests/test_proxy_speculation.py`), plus a one-off injected failing test; it is not a run of the default prompt against the full repository test suite. The harness's full disclosure and raw samples are [here](benchmarks/results/live_proxy_openrouter_2026-12-15.md) ([JSON](benchmarks/results/live_proxy_openrouter_2026-12-15.json)). The report's “p50” uses the upper-middle ordered sample (not the average of the two middle samples); ratios use that convention. Passthrough and speculative means were 878 ms and 281 ms, also unpaired and strongly affected by four already-ready hits. Provider usage for canceled/losing branches was unavailable, so token overhead remains unknown.

To run the checked-in live comparison against an endpoint you are authorized to use (it may incur inference charges), install the development extra and set the provider key through your secret manager or shell environment:

```bash
export OPENAI_API_KEY="<from-your-secret-manager>"
python benchmarks/benchmark_proxy_live.py \
  --endpoint https://openrouter.ai/api/v1 \
  --model upstage/solar-mini-4-5 \
  --steps 8 --mode both
```

That command runs the checked-in harness and is **not** an exact reproduction of the temporary modified workload reported above.

## Install for development

The import package is `spec_agent`; the command is `spec-agent`. The project distribution is `spec-agent-ste`. The unrelated PyPI project named [`spec-agent`](https://pypi.org/project/spec-agent/) is **not this repository**—do not use `pip install spec-agent`. Install from this source checkout until a release under the `spec-agent-ste` name is published.

```bash
git clone https://github.com/soggybiscuits02/spec-agent.git
cd spec-agent
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pre-commit install
spec-agent doctor --workspace .
python -m pytest -q
python examples/quickstart_wrap.py
```

For a deployment image or reproducible environment, install from a reviewed, pinned commit rather than a floating branch:

```bash
python -m pip install "spec-agent-ste @ git+https://github.com/soggybiscuits02/spec-agent.git@<reviewed-commit>"
```

The runtime itself has no mandatory third-party dependencies. `.[dev]` adds test and commit-hook tooling; `.[openai]` is only needed for the optional OpenAI SDK adapters/benchmarks, not for the HTTP proxy. `spec-agent doctor` is an **offline** check: it does not send a test prompt, validate an API key, or prove provider connectivity. It never prints credential values.

## Try it locally

```bash
python examples/quickstart_wrap.py
```

The demo starts a local mock OpenAI-compatible target and the real STE HTTP proxy, runs the repository's real `pytest -q`, and prints measured hit/miss TTFT and proxy counters. It uses an exact-output replay predictor to make the mechanism deterministic, then injects a temporary failing test to show a miss and preserve its failure report. **This is an upper-bound replay demonstration—not a learned-predictor evaluation, live-model benchmark, or claim about provider cancellation.** The script cleans up its temporary test file on completion.

One captured run in this workspace (times are machine- and load-dependent):

| Case | Client-observed TTFT | Full proxy request | Outcome |
|---|---:|---:|---|
| Warm verified follow-up | 1.9 ms | 2.0 ms | Candidate served; 1 verified hit |
| Forced failing-tool miss | 304.3 ms | 304.5 ms | Candidate rejected; upstream correction used |

The mock continuation deliberately waits 300 ms. These measurements demonstrate that the local prefetch path can overlap that delay in this fixture; they do **not** establish end-to-end speedup for a real model or tool.

## Integration hooks

Use the hook that matches the agent's actual transport. These adapters are opt-in and do not grant tools or change the agent's approval policy. For a coding agent, paste [`SETUP_PROMPT.md`](SETUP_PROMPT.md) and follow [`setup.md`](setup.md) — including the STOP cases. Do not invent a new protocol adapter.

### HTTP model-call hook

`wrap` starts the existing client command and points its configured API base URL at the local proxy. It works only when that client honors the relevant environment variable; it is not a universal SDK/framework hook. Keep the provider key in the environment where the client already expects it:

```bash
export OPENAI_API_KEY="..."  # example: load from your secret manager, not source control
spec-agent wrap \
  --protocol openai \
  --upstream https://api.openai.com/v1 \
  --workspace "$PWD" \
  --summary \
  -- python -m your_agent
```

For Anthropic Messages, use `--protocol anthropic --upstream https://api.anthropic.com` and ensure the client supports `ANTHROPIC_BASE_URL`. The client command and exact SDK/harness version matter: test the chosen combination in your own staging environment. `wrap` sets only the base URL environment variable; it does not create credentials or execute agent tools.

### MCP tool-observation hook

`mcp-wrap` relays an MCP stdio server and records completed `tools/call` observations. Put it in the MCP host's server command/args field, retaining your existing server command after `--`. For example, a generic MCP JSON configuration fragment is:

```json
{
  "mcpServers": {
    "workspace-files": {
      "command": "spec-agent",
      "args": [
        "mcp-wrap", "--workspace", "/absolute/path/to/repository", "--summary", "--",
        "uvx", "mcp-server-filesystem", "/absolute/path/to/repository"
      ]
    }
  }
}
```

Replace the example server command with the one you already use, and adapt the fragment to the specific MCP host's configuration format. Use an absolute workspace path. Launch the model client with `spec-agent wrap --workspace /same/absolute/path ...`; when both commands run as the same OS user with the same state-home environment, they resolve the same workspace-isolated state path by default. You can set `XDG_STATE_HOME` before launching both to choose a state directory. On Windows, protect that directory with an appropriate user-only ACL.

The persistent Bayesian state contains tool names, arguments, and observed result text. It is stored outside the Git workspace by default to avoid self-referential fingerprints, but the data is not anonymized. Apply your normal data classification, access control, retention, and deletion rules. Do not commit the state file or pass secrets in tool output.

### In-process engine

For custom Python agents, integrate `SpeculativeAgentEngine` at the tool/observation boundary. Supply your target model, observation predictor, tool executor, and verifier explicitly. Only the caller executes tools; opt in to early dispatch only for tools your executor can safely run before full request validation. See [architecture](docs/ARCHITECTURE.md) and the public examples/tests before connecting a production agent.

A single Python controller can provide one verifier implementation to both in-process stacks:

```python
from spec_agent import SpeculativeAgentEngine, TurnSpeculationController
from spec_agent.proxy import OpenAIChatCompletionsProxy

controller = TurnSpeculationController(verifier=my_verifier)
engine = SpeculativeAgentEngine(target, predictor, turn_controller=controller)
proxy = OpenAIChatCompletionsProxy(
    upstream_base_url,
    turn_controller=controller,
)
```

`my_verifier` implements `verify(predicted, actual, mode=..., **kwargs) -> bool`; exceptions and non-`True` results fail closed. Because the proxy also checks request envelopes, history prefixes, call IDs, and canonicalized target inputs, a custom verifier cannot relax those protocol-integrity checks. The controller must be safe for concurrent calls if used by a running proxy. **This does not merge the products:** CLI `wrap` remains a transparent HTTP adapter and does not invoke `SpeculativeAgentEngine`; the engine executes its caller-supplied tool executor, while the proxy only observes the client's tool loop.

Native OpenAI function schemas are currently an in-process engine adapter feature, not something `wrap` adds to client requests. For that path, configure `OpenAICompatibleTarget(client, model, tools=schemas)`; the caller still owns tool authorization and execution.

### Copyable Coding Agent Prompt

Paste this into the coding assistant that can inspect your repository, then review its proposed changes before applying them:

> Inspect this repository and identify the actual agent framework, model API protocol, MCP configuration, tool-execution path, and test commands. Propose the smallest reversible integration with `spec-agent` using only documented surfaces: `spec-agent wrap` for a client that honors its documented base-URL environment variable, `spec-agent mcp-wrap` for an existing MCP stdio server, or the in-process `SpeculativeAgentEngine` API for a custom Python agent. First return a plan naming exact files, commands, and versions; do not edit yet. Keep the existing model/tool approvals, authentication, and execution behavior unchanged. Never put API keys in code, config committed to Git, prompts, or logs. Keep persistent tool-observation state outside the repository and call out its contents/retention implications. Do not claim compatibility, speedup, quality improvement, or provider-side cancellation without a test against the exact client/provider/version. Include a local mock-based end-to-end test and a rollback plan. If this repository's client does not use one of the supported surfaces, stop and explain the missing adapter rather than guessing.

Integrate spec-agent (Speculative Tool Execution) into this repository.

Read the canonical instructions before you plan or edit:
https://github.com/soggybiscuits02/spec-agent/blob/main/setup.md

If you cannot fetch that URL, stop and ask me to paste setup.md. Do not guess.
Inspect this repository and identify the actual agent framework, model API protocol, MCP configuration, tool-execution path, and test commands. Propose the smallest reversible integration with `spec-agent` using only documented surfaces: `spec-agent wrap` for a client that honors its documented base-URL environment variable, `spec-agent mcp-wrap` for an existing MCP stdio server, or the in-process `SpeculativeAgentEngine` API for a custom Python agent. First return a plan naming exact files, commands, and versions; do not edit yet. Keep the existing model/tool approvals, authentication, and execution behavior unchanged. Never put API keys in code, config committed to Git, prompts, or logs. Keep persistent tool-observation state outside the repository and call out its contents/retention implications. Do not claim compatibility, speedup, quality improvement, or provider-side cancellation without a test against the exact client/provider/version. Include a local mock-based end-to-end test and a rollback plan. If this repository's client does not use one of the supported surfaces, stop and explain the missing adapter rather than guessing.

Hard rules:
1. First output a plan only: harness name and version, protocol (OpenAI Chat Completions / Anthropic Messages / MCP stdio / in-process Python / unsupported), exact files you would change, exact commands, rollback. Wait for approval. Do not edit yet.
2. Use only documented surfaces from setup.md: `spec-agent wrap`, `spec-agent serve`, `spec-agent mcp-wrap`, or in-process `SpeculativeAgentEngine`. No other integration.
3. Match the scenario in setup.md that fits this repo, including STOP cases. Do not claim Cursor, Claude Code, Aider, LangGraph, LangChain, Codex, OpenHands, or any named client is compatible unless that scenario says to try a specific command and how to verify.
4. spec-agent must not execute tools, change approvals, or mint credentials. Keep the existing tool loop. Never put API keys in code, git, prompts, logs, or config committed to the repo.
5. First integration: no `--parallel-safe-tool`, no clean_pass_summary, no counterfactual synthesis, `--max-prefetch-branches 1`.
6. Predictor state stays outside the git workspace. Call out the state path and that it stores tool names, arguments, and result text.
7. Do not claim speedup, quality improvement, KV-cache reuse, or provider-side cancellation. Success criteria: (a) the agent still works in pass-through, (b) `wrap --summary` / proxy counters show hits>0 on a second identical read-only tool with an unchanged workspace. If hits stay 0, follow setup.md “hits stay zero” and stop — do not invent a new adapter.
8. Add a one-command rollback (stop wrapping / unset base URL).

`serve` and `wrap` are transparent HTTP proxies; they do not invoke tools or call `SpeculativeAgentEngine`. The engine and proxy retain distinct protocol parsing, I/O, and commit lifecycles; only in-process users can explicitly share a `TurnSpeculationController` verifier instance across both APIs. The caller remains responsible for tool execution. Single-tool prefetch can select up to `--max-prefetch-branches` candidates (1–16; default 1), bounded by concurrency, token, response-buffer, and episode limits. Multi-tool parallel speculation remains at one joint candidate. Candidate reuse requires matching protocol, request envelope, credential scope, preceding history, call IDs, and canonical tool results. Local cancellation is not proof that a remote provider stopped inference or billing.

The standalone engine can use native OpenAI function schemas through `OpenAICompatibleTarget(..., tools=schemas)`. The default adapter mode retains the repository's compact `agent_tool` wrapper. `OpenAICompatibleWorldModel` sends only the tool name, arguments, and an optional caller-provided workspace digest—not the full conversation history. Engine model calls time out by default after 30 seconds and predictor calls after 5 seconds; pass `None` to disable either deadline. `IsolatedToolRunner(read_only_tools=(...))` executes declared read-only commands against the source tree without copying it and checks a Git-visible integrity digest before/after; mutating tools retain disposable copies by default. Install `pip install -e '.[openai]'` for the optional OpenAI-compatible SDK.

## Checked-in deterministic ablations

`python benchmarks/benchmark_ablation.py` regenerates raw JSON and Markdown results in `benchmarks/results/`. These use synthetic outcomes over localhost HTTP/SSE; they are protocol correctness and branch-cost tests, **not live-LLM latency or speedup evidence**.

| Configuration | Stable hits / guesses | Volatile hits / guesses | Wasted branches | t+2 prefix match |
|---|---:|---:|---:|---:|
| Full | 8 / 8 | 0 / 0 | 0 | 8 / 8 |
| No ASV | 0 / 3 | 0 / 0 | 3 | N/A |
| No gate | 8 / 8 | 0 / 3 | 3 | 8 / 8 |
| No rewrite | 8 / 8 | 0 / 0 | 0 | 0 / 8 |

Alternating bimodal PASS/FAIL_A fixture:

| Maximum branches | Branches launched | Hits / guesses | Hit rate | Wasted branches |
|---:|---:|---:|---:|---:|
| K=1 | 12 | 6 / 12 | 50% | 6 |
| K=2 | 24 | 12 / 12 | 100% | 12 |

K=2 recovers 50 percentage points in this fixture by launching 12 additional candidates and charging 12 losing sibling branches. See [raw results](benchmarks/results/ablation_2026-12-13.json) and [benchmark methodology](docs/BENCHMARKING.md).

## Opt-in clean test summaries (experimental)

The transparent proxy can explicitly project only narrowly recognized, warning-free successful pytest, unittest, or Cargo output to a stable summary, and can retain a bounded prior test-failure summary by stable suite key across workspace-digest changes:

```python
proxy = OpenAIChatCompletionsProxy(
    upstream_base_url,
    clean_pass_summary=True,
    enable_counterfactual_synthesis=True,
    counterfactual_transition_confidence=0.8,
)
```

The counterfactual path requires both flags and a caller-supplied workspace digest. It is disabled by default. It assumes the test count is unchanged across the edit (`N_total = passed + failed`); adding or removing tests yields a predicted count mismatch and therefore a safe miss/fallback, not a newly inferred suite size. Unknown lines, warnings, captured output, skips, nonzero exit status, stderr, or unsupported summaries remain unprojected and follow the ordinary miss/fallback path. The confidence is an explicit operator-supplied transition estimate—not a learned or calibrated probability. The local HTTP/SSE mechanism trace and its limits are documented in [benchmarking](docs/BENCHMARKING.md).

## Boundaries and safety

- A speculative hit is only correct relative to the configured verifier/canonicalizer. Lossy abstraction can discard task-relevant evidence; verify outcomes before trusting an application-specific projection.
- Mutating tools are not generally reversible. Early dispatch is only for executor-declared safe tools; use disposable workspaces for stronger isolation, understanding they are not OS sandboxes.
- The proxy is loopback-first and bounded, but is an experimental local integration—not an internet-facing service or an authorization layer.
- No provider KV-cache rollback, remote cancellation guarantee, task-quality result, representative live-model speedup, or named-agent compatibility claim is established here.

For formal assumptions and runtime invariants, see [formal model](docs/FORMAL_MODEL.md), [proofs and limits](docs/PROOFS.md), [proxy design](docs/TRANSPARENT_PROXY_PLAN.md), and [roadmap](docs/ROADMAP_V5.md). Contributions and bug reports are welcome; run `python -m pytest -q` before opening a PR.
