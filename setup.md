# spec-agent setup — every integration scenario

**Status:** experimental `v0.4.0`. This file is the canonical integration manual. Paste [`SETUP_PROMPT.md`](SETUP_PROMPT.md) into a coding agent. Documentation map: [`docs/README.md`](docs/README.md).

spec-agent does **not** run your tools and does **not** replace your agent. It either (1) sits on the **model HTTP wire** and prefetches the *next* model continuation after a tool result it has seen before, or (2) you call `SpeculativeAgentEngine` inside a Python tool loop you already own.

Install the distribution **`spec-agent-ste`**. The PyPI project `spec-agent` is unrelated. Do not `pip install spec-agent`.

```bash
python -m pip install "spec-agent-ste @ git+https://github.com/soggybiscuits02/spec-agent.git@<reviewed-commit>"
```

Until a release is published, pin a commit. The import package is `spec_agent`; the CLI is `spec-agent`.

---

## 0. Decision tree (pick one path, then stop)

Answer in order. The first “yes” wins.

| # | Question | Path |
|---|---|---|
| 1 | Does this process send **OpenAI Chat Completions** (`POST /v1/chat/completions` or `/chat/completions`) **and** put tool results back on the next request as `role: tool` messages **and** honor `OPENAI_BASE_URL` or a documented base-URL env var? | **[A. wrap / serve — OpenAI](#a-openai-chat-completions--wrap--serve)** |
| 2 | Same, but **Anthropic Messages** (`POST /v1/messages`) and `ANTHROPIC_BASE_URL`? | **[B. wrap / serve — Anthropic](#b-anthropic-messages--wrap--serve)** |
| 3 | Is this an **IDE** (Cursor, Continue, Cline, Roo, VS Code) where you can set a persistent OpenAI-compatible Base URL? | **[C. IDE serve](#c-ide-persistent-serve-cursor-continue-cline-roo)** |
| 4 | Does the agent talk to **OpenRouter, LiteLLM, vLLM, or another OpenAI-compatible gateway**? | **[D. Compatible gateways](#d-openrouter-litellm-vllm-ollama-azure-compatible)** |
| 5 | Do tools run over **MCP stdio** (`tools/call` JSON-RPC)? | **[E. MCP](#e-mcp-stdio--learn-only)** (learning only; combine with A/B for prefetch) |
| 6 | Do you own a **Python** `model → tool → model` loop (LangGraph node, custom harness, OpenAI Agents SDK Python)? | **[F. In-process engine](#f-in-process-python-engine)** |
| 7 | Anything else (Responses with `previous_response_id`, hardcoded `api.openai.com`, tools that never re-enter HTTP, browser-only clients)? | **[Z. Unsupported — STOP](#z-unsupported--stop)** |

If you cannot prove (1) or (2) with a real request dump, you do not have wrap compatibility. Do not “try wrap anyway” on Claude Code / Cursor / Codex without the checks in those sections.

**Success is not speedup.** Success is: agent still works, then counters show `hits > 0` on a **second identical read-only tool** with an **unchanged** workspace. First call is always a miss.

---

## 1. Non-negotiable rules

1. spec-agent **never executes tools**. The harness remains the only executor.
2. Local `Task.cancel()` / closing a prefetch stream is **not** proof the provider stopped inference or billing. Speculation can cost extra tokens on a miss.
3. Do not bind the proxy off loopback. No TLS. Not an internet-facing service.
4. Never commit API keys, `.spec_agent_cache/`, or Bayesian state JSON.
5. First integration: `--max-prefetch-branches 1`, **no** `--parallel-safe-tool`, **no** clean-pass / counterfactual flags.
6. `--workspace` must be an existing Git checkout for persistent predictions. No git → predictor abstains.
7. State files store **tool names, arguments, and result text**. Keep them outside the workspace (default). Treat as sensitive.
8. Do not enable mutating-tool speculation. Parallel prefetch is allowlist-empty by default for a reason.

---

## 2. Install and doctor (all OS)

### 2.1 macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "spec-agent-ste @ git+https://github.com/soggybiscuits02/spec-agent.git@<reviewed-commit>"
spec-agent doctor --workspace /absolute/path/to/your/repo --protocol openai
```

### 2.2 Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "spec-agent-ste @ git+https://github.com/soggybiscuits02/spec-agent.git@<reviewed-commit>"
spec-agent doctor --workspace $PWD --protocol openai
```

`doctor` is **offline**. It does not validate the API key or hit the network. Warnings are not failures. Exit code 1 only on errors (bad workspace path).

### 2.3 From this source tree (contributors)

```bash
python -m pip install -e ".[dev]"
pre-commit install
spec-agent doctor --workspace .
python -m pytest -q
python examples/quickstart_wrap.py
```

### 2.4 Docker / CI image

Install from a **pinned commit**, not `main`. Run the proxy on `127.0.0.1` inside the same network namespace as the client. Do not publish port 8787.

---

## 3. How wrap actually speeds a harness

```text
1. Model HTTP response contains a tool call          (proxy observes)
2. Harness runs the tool locally                     (unchanged, not skipped)
3. Proxy predicts the observation + prefetches next  (extra upstream call)
4. Harness POSTs the real tool result
5. If canonical result matches, proxy serves the
   prefetched continuation (client TTFT can be ~local)
6. If not, real upstream runs (miss; you still paid for 3)
```

Wrap only helps when **step 4 uses the same HTTP proxy** as step 1, with matching protocol, model, tools, sampling, headers, conversation prefix, and tool-call IDs.

Cold start: miss. Repeat same tool + same Git-visible tree: possible hit. Edit files: old prediction dropped.

---

## A. OpenAI Chat Completions — wrap / serve

### A1. Process wrapper (CLI agents, Python scripts, Aider if it honors the env)

```bash
export OPENAI_API_KEY="..."    # already required by your client; do not echo

spec-agent wrap \
  --protocol openai \
  --upstream https://api.openai.com/v1 \
  --workspace /absolute/path/to/repo \
  --summary \
  -- python -m your_agent
```

`wrap` sets `OPENAI_BASE_URL=http://127.0.0.1:<ephemeral>/v1` in the **child** only.

### A2. Client uses `OPENAI_API_BASE` (Aider, some LangChain, older SDKs)

```bash
spec-agent wrap \
  --protocol openai \
  --upstream https://api.openai.com/v1 \
  --base-url-env OPENAI_API_BASE \
  --workspace /absolute/path/to/repo \
  --summary \
  -- aider --model gpt-4.1
```

### A3. Client uses another env var

```bash
spec-agent wrap --protocol openai --upstream https://api.openai.com/v1 \
  --base-url-env YOUR_EXACT_VAR --workspace /abs/repo --summary -- your-command
```

`--base-url-env` must be a single identifier `[A-Za-z_][A-Za-z0-9_]*`.

### A4. Verify pass-through before learning

First run **without** `--workspace`. Agent must behave as today. Summary hits ≈ 0. If the agent cannot reach the model, it does not honor the base URL → **STOP** ([Z](#z-unsupported--stop)).

### A5. Verify a hit

1. Add `--workspace /abs/repo` (Git checkout).
2. Run a **slow, read-only, repeatable** tool twice without editing files (`pytest -q` on a green tree is the intended case).
3. On process exit, `--summary` JSON should show `prefetch_attempts > 0` and, on the second identical call, `speculative_hits > 0` (field names as printed).

If the client does not send `messages[].role == "tool"` (or equivalent Chat Completions tool result) on the follow-up POST, hits stay 0 forever.

### A6. Streaming

Streaming Chat Completions is supported. Non-SSE / unknown event shapes pass through with no speculation. Do not change the client’s `stream` flag for the first integration.

---

## B. Anthropic Messages — wrap / serve

```bash
export ANTHROPIC_API_KEY="..."

spec-agent wrap \
  --protocol anthropic \
  --upstream https://api.anthropic.com \
  --workspace /absolute/path/to/repo \
  --summary \
  -- your-anthropic-harness
```

Support is **narrow**: one client-managed `tool_use` turn, matching `tool_result` string content, recognized Messages JSON/SSE shapes. Other blocks, batched unknown tools, or malformed events pass through.

Confirm the client honors `ANTHROPIC_BASE_URL`. If it hardcodes `api.anthropic.com`, **STOP**.

`--protocol auto` sets both `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` (for clients that pick a protocol at runtime).

---

## C. IDE persistent serve (Cursor, Continue, Cline, Roo)

`wrap` cannot start a GUI. Use `serve`, then point the IDE at the loopback URL.

```bash
spec-agent serve \
  --upstream https://api.openai.com/v1 \
  --host 127.0.0.1 \
  --port 8787 \
  --workspace /absolute/path/to/repo
```

Set the IDE’s OpenAI-compatible **Base URL** to `http://127.0.0.1:8787/v1`. Keep the provider API key in the IDE’s secret store.

| Client | Try | Verify | If it fails |
|---|---|---|---|
| **Cursor** | Settings: OpenAI base URL → `http://127.0.0.1:8787/v1` | Agent still chats. Then run the same read-only tool twice; you cannot see `--summary` unless you watch the serve process logs/counters. Prefer `wrap` for CLI. | Cursor often does **not** send Chat Completions tool results through this URL (tools are local). Treat as **unsupported** until you capture a follow-up POST with `role: tool`. |
| **Continue.dev** | `~/.continue/config.json` `apiBase` | Same capture test | If `apiBase` is ignored for tools, STOP |
| **Cline / Roo** | Provider base URL field | Same | STOP if tools bypass HTTP |
| **VS Code Copilot** | Do not use | — | **Unsupported** |
| **Claude Code IDE** | See [H](#h-claude-code) | | |

Do not claim IDE compatibility in a PR. Record: base URL set, one captured request path, hit/miss unknown unless counters are visible.

---

## D. OpenRouter, LiteLLM, vLLM, Ollama, Azure-compatible

`--upstream` is the **origin plus API prefix** the client already uses.

```bash
# OpenRouter
spec-agent wrap --protocol openai \
  --upstream https://openrouter.ai/api/v1 \
  --workspace /abs/repo --summary -- python -m your_agent

# Local vLLM
spec-agent wrap --protocol openai \
  --upstream http://127.0.0.1:8000/v1 \
  --workspace /abs/repo --summary -- python -m your_agent

# LiteLLM proxy you already run
spec-agent wrap --protocol openai \
  --upstream http://127.0.0.1:4000/v1 \
  --workspace /abs/repo --summary -- python -m your_agent
```

Keep the same `OPENAI_API_KEY` / `OPENROUTER_API_KEY` the client already uses. Wrap forwards credentials to the **configured upstream only**.

Ollama’s OpenAI shim: only if the client uses Chat Completions tool calls and tool-result follow-ups. Many Ollama setups never send tools through HTTP → **STOP**.

Azure OpenAI: only if the client uses the same Chat Completions shape on a single `--upstream` origin. If it needs extra Azure headers wrap does not document, **STOP** rather than forking the proxy.

---

## E. MCP stdio — learn only

`mcp-wrap` relays bytes and records completed `tools/call` results. It **does not prefetch** a model continuation.

```bash
spec-agent mcp-wrap --workspace /abs/repo --summary -- \
  uvx mcp-server-filesystem /abs/repo
```

Host config fragment (adapt to the host’s schema):

```json
{
  "mcpServers": {
    "workspace-files": {
      "command": "spec-agent",
      "args": [
        "mcp-wrap", "--workspace", "/abs/repo", "--summary", "--",
        "uvx", "mcp-server-filesystem", "/abs/repo"
      ]
    }
  }
}
```

To *prefetch*, the **model client** must still go through `wrap`/`serve` with the **same** `--workspace` and OS user (same default state file). MCP-only changes nothing about TTFT.

If MCP result text is not the same string the chat follow-up will send, shared learning will not hit. That is expected. Do not rewrite tool payloads to force a match.

---

## F. In-process Python engine

Use this when you own the step function and **cannot** point HTTP at wrap, or you want engine-side early dispatch.

This is a **rewrite of the tool step**, not a one-liner. `wrap` does **not** call `SpeculativeAgentEngine`.

```python
import sys
from spec_agent import (
    SpeculativeAgentEngine,
    BayesianOutcomeModel,
    GitWorkspaceFingerprint,
)
from spec_agent.tools import SubprocessTool

fingerprint = GitWorkspaceFingerprint(".")
predictor = BayesianOutcomeModel(fingerprint)

tools = SubprocessTool(
    {"pytest_suite": lambda _args: (sys.executable, "-m", "pytest", "-q")},
    cwd=".",
    read_only_tools=("pytest_suite",),  # only names safe to start before stream end
)

async def target(history):
    # First turn: {"tool": "<name>", "args": {...}}
    # After role==tool: {"content": "..."}
    ...

engine = SpeculativeAgentEngine(target, predictor, verification_mode="exact")
history, elapsed, verified = await engine.execute_step_speculative(history, tools)
```

Native OpenAI function schemas (optional):

```python
from spec_agent.models.local_vllm import OpenAICompatibleTarget
target = OpenAICompatibleTarget(client, model, tools=openai_tool_schemas, streaming=True)
```

Without `tools=`, the adapter uses a synthetic `agent_tool` wrapper. Do **not** use that if the harness already has real tool names.

Only put a name in `read_only_tools` / `early_dispatch_safe_tools` if starting it before the request is fully parsed is safe. Mutating tools: sequential, or `IsolatedToolRunner` (copies the tree; expensive).

Engine defaults: 30s target timeout, 5s predictor timeout. Pass `None` to disable.

Public HTTP gateway `SpecAgentHTTPServer` is a **loopback engine RPC** (`POST /v1/step`), not an OpenAI proxy. Do not point Cursor at it.

---

## G. LangGraph / LangChain

### G1. Chat model uses OpenAI SDK + `base_url` / env

Launch the **same process that makes chat HTTP calls** under wrap ([A](#a-openai-chat-completions--wrap--serve)).

```bash
spec-agent wrap --protocol openai --upstream https://api.openai.com/v1 \
  --workspace /abs/repo --summary -- python -m your_graph
```

If you construct `ChatOpenAI(base_url=...)` in code, either:

- remove the hardcoded base_url so `OPENAI_BASE_URL` applies, or
- **STOP** and use [F](#f-in-process-python-engine) at the tool node instead of fighting two base URLs.

### G2. Tools are LangGraph nodes, results never sent back as Chat Completions `tool` messages

Wrap will **not** speculate. Integrate at the node with [F](#f-in-process-python-engine), or STOP.

### G3. `langchain-anthropic`

Same as [B](#b-anthropic-messages--wrap--serve). Confirm `ANTHROPIC_BASE_URL` is read by that package version.

Do not add a LangGraph “STE node” that re-executes tools.

---

## H. Claude Code

1. Confirm this Claude Code version documents `ANTHROPIC_BASE_URL` (or pass `--base-url-env` for the var it actually reads).
2. If undocumented, **STOP**. Do not MITM with a proxy on another host.
3. If documented:

```bash
spec-agent wrap --protocol anthropic --upstream https://api.anthropic.com \
  --workspace /abs/repo --summary -- claude
```

4. Claude Code tools are often **local** and may not echo raw tool results on `/v1/messages`. Capture one follow-up request. No `tool_result` on the wire → hits = 0 → **STOP**.

Never wrap Claude Code with `--protocol openai`.

---

## I. Aider

Aider historically reads `OPENAI_API_BASE` (not `OPENAI_BASE_URL`).

```bash
spec-agent wrap --protocol openai --upstream https://api.openai.com/v1 \
  --base-url-env OPENAI_API_BASE \
  --workspace /abs/repo --summary -- \
  aider --model gpt-4.1
```

Aider must use the OpenAI-compatible path, not a provider-specific backend that bypasses that env. After wrap, `/commit` and repo edits still run in Aider. Check `--summary` after a session that ran the **same** read-only command twice.

If Aider talks to Anthropic natively, use [B](#b-anthropic-messages--wrap--serve) with `--base-url-env` set to whatever that Aider version documents.

---

## J. Cursor

See [C](#c-ide-persistent-serve-cursor-continue-cline-roo). Default assumption: **unsupported for STE hits**, because Cursor typically executes tools inside the editor and may not replay results through Chat Completions.

Allowed work: set Base URL for pass-through chat **only if** the user understands there may be zero speculation. Do not write “Cursor integration complete.”

---

## K. OpenAI Agents SDK (Python)

If the SDK sends Chat Completions (or documented compatible HTTP) and respects `OPENAI_BASE_URL`:

```bash
spec-agent wrap --protocol openai --upstream https://api.openai.com/v1 \
  --workspace /abs/repo --summary -- python your_agents_entry.py
```

If it uses the **Responses** API with `previous_response_id` or `conversation`, wrap is pass-through-only for those requests → **no STE**. Use [F](#f-in-process-python-engine) or STOP.

---

## L. AutoGen / CrewAI / similar Python crews

Same split as LangGraph: wrap the process **if and only if** chat HTTP includes tool results. Many crews call tools in-process and send natural-language observations — those strings must still appear as protocol tool results or wrap will not match.

Otherwise [F](#f-in-process-python-engine) at the crew’s tool boundary, or STOP.

---

## M. OpenHands / SWE-agent / Mini-SWE / Codex CLI

| Harness | Default |
|---|---|
| **OpenHands** | Often its own runtime + browser. Do not claim wrap. Inspect whether the LLM HTTP is Chat Completions with tool messages. If yes, wrap that worker process only. If no, STOP. |
| **SWE-agent** | Inspect the model backend. OpenAI-compatible + env base URL → [A](#a-openai-chat-completions--wrap--serve). Else STOP. |
| **Codex CLI** | No compatibility claim. If it documents an OpenAI base URL and Chat Completions tool loop, try wrap in a throwaway clone. Otherwise STOP. |

Do not patch these harnesses to emit fake tool messages so STE can hit.

---

## N. OpenAI Responses API

- Stateless `POST /v1/responses` with `input` and no `previous_response_id` / `conversation`: proxy may observe; still conservative.
- `previous_response_id` or server-managed `conversation`: **pass-through, no speculation**.

If the harness is Responses-stateful, **STOP** for STE (chat still works if you only needed a proxy).

---

## O. Parallel tool calls

Default: parallel prefetch **off** (empty allowlist). Multi-tool batches pass through.

To enable, every name in the batch must be listed, 2–`--max-parallel-tools` (default 4):

```bash
spec-agent wrap --protocol openai --upstream https://api.openai.com/v1 \
  --workspace /abs/repo \
  --parallel-safe-tool read_file \
  --parallel-safe-tool list_dir \
  --max-parallel-tools 4 \
  --summary -- python -m your_agent
```

Only allow tools that are safe to predict jointly (read-only, no ordering side effects). Do this **after** single-tool hits work.

---

## P. Windows-specific

- Activate `.venv\Scripts\Activate.ps1`.
- `wrap` loopback only: `127.0.0.1`, `localhost`, `::1`.
- Default state home is `XDG_STATE_HOME` if set, else `~/.local/state/...` (may be unusual on Windows). Set `XDG_STATE_HOME` to a user-only directory, e.g. `%LOCALAPPDATA%\spec-agent-state`, **outside** the repo. Protect with a user ACL.
- `find` / POSIX commands in *your* tools are your problem; the proxy does not run them.
- MCP stdin relay is supported on current `v0.4.0` Windows CI. If `mcp-wrap` drops frames, file a bug; do not busy-loop a polyfill.

---

## Q. No Git workspace

Without a readable Git checkout, `GitWorkspaceFingerprint` abstains. Wrap still **pass-throughs**. Persistent Bayesian learning will not help.

Options: run inside a git repo, or in-process pass a custom `WorkspaceFingerprint` that hashes the files **you** declare. Do not hash secrets.

---

## R. Mutating tools (write, git commit, deploy, HTTP POST)

Do not mark them parallel-safe or early-dispatch-safe. The real tool still runs once on a hit path in wrap (harness executes it). The risk is **wrong continuation** if verification is too loose, and **double execution** only in engine early-dispatch bugs — current engine must reuse a completed matching preflight, never re-run it.

If a tool is not idempotent, keep verification `exact` and do not use prefix/semantic modes.

---

## S. Clean-pass summaries and counterfactual synthesis

**Do not enable on first integration.**

These are opt-in Python constructor flags on `OpenAIChatCompletionsProxy` / the engine (`clean_pass_summary=True`, `enable_counterfactual_synthesis=True`, explicit confidence in `(0.5, 1]`). They project only narrow pytest/unittest/cargo **successful** footers, and may predict “N passed” after a digest change using the **old** test count. Added/removed tests → miss.

CLI wrap/serve on v0.4.0 does not expose these as flags unless later documented. If they are not on the CLI you installed, do not invent flags.

---

## T. Credentials, state, retention

| Item | Rule |
|---|---|
| Provider keys | Child environment only. Never logged. Forwarded only to `--upstream`. |
| `--workspace` | Absolute path. Git root preferred. |
| State file | Outside workspace. Default: `$XDG_STATE_HOME/spec-agent/bayesian-<hash>.json`. Override: `--state-path` / `--bayesian-state-file` **and** `--workspace`. |
| `SPEC_AGENT_STATE_PATH` | `wrap` sets this in the child when a state file is configured, so mcp-wrap can share it. |
| Contents | Tool names, args, outputs. Not anonymized. Apply your retention/deletion policy. |
| Docker | Mount state dir with `0600`-equivalent perms; not in the image. |

---

## U. Rollback

```bash
# stop using wrap: run the agent the old way
python -m your_agent

# IDE: remove the custom Base URL, stop `spec-agent serve`

# delete learned state (optional)
rm -f "$XDG_STATE_HOME/spec-agent/bayesian-"*.json
```

No repo file should be required for rollback. If a PR hardcoded `base_url=http://127.0.0.1:8787`, revert that PR.

---

## V. Debugging: hits stay zero

Work this list in order. Stop at the first failure.

1. Does `--summary` print at all? If wrap never started the child, fix the command after `--`.
2. `prefetch_attempts == 0`: tool calls are not visible on supported paths, or predictor abstained (no git / cold / ineligible request).
3. Capture one HTTP follow-up (local proxy). Confirm tool result is in the body the adapter parses (`role: tool` + `tool_call_id`, or Anthropic `tool_result`).
4. Confirm protocol matches `--protocol`.
5. Confirm the second call is the **same tool name + args** and the workspace digest did not change.
6. Fast tools (< continuation TTFT) can miss the overlap window; you may still see hits with ~2 ms TTFT if prefetch finished. That is OK.
7. Unique tools (one-off shell) will never hit. Use a repeatable read-only tool for the proof.
8. If still zero: **this harness is not on a documented surface.** Do not add a custom protocol parser in the user’s repo.

---

## W. Measuring (after hits exist)

Compare the **same** prompt with and without wrap. Report hit rate, next-turn TTFT, and that **cancelled-branch token cost may be unknown**. Do not publish `hit_only` ratios that divide network TTFT by local splice time as “Nx speedup.”

Optional live runner in this repo: `benchmarks/benchmark_proxy_live.py` (needs a key, not run in CI). The README reports one unpaired OpenRouter trace; do not copy its ratios into a harness PR as a compatibility or speedup claim.

---

## X. `serve` vs `wrap` vs `mcp-wrap` vs engine vs `SpecAgentHTTPServer`

| Command | What it is | Tools | Prefetch |
|---|---|---|---|
| `wrap` | Child + ephemeral loopback proxy + base URL env | Harness | Yes, if protocol matches |
| `serve` | Long-running loopback proxy | Harness | Same |
| `mcp-wrap` | Stdio JSON-RPC relay | MCP server | **No** |
| `SpeculativeAgentEngine` | In-process library | Your executor | Yes |
| `SpecAgentHTTPServer` | Authenticated `POST /v1/step` to the **engine** | Your executor | N/A (not OpenAI) |

---

## Y. CLI flag checklist (v0.4.0)

**wrap:** `--upstream` (required), `--protocol openai|anthropic|auto`, `--workspace`, `--summary`, `--base-url-env`, `--state-path` / `--bayesian-state-file`, `--host` (loopback), `--max-request-bytes`, `--max-concurrent-requests`, `--max-concurrent-prefetches`, `--prefetch-ttl-ms`, `--max-prefetch-branches` (1–16, default 1), `--parallel-safe-tool` (repeatable), `--max-parallel-tools`, `--prefetch-compute-weight-ms-per-unit`.

**serve:** same proxy options plus `--port` (default 8787). No `--protocol` on serve in v0.4.0 → both OpenAI and Anthropic adapters enabled (`auto`). No `--summary` on serve (process does not exit).

**mcp-wrap:** `--workspace`, `--state-file`, `--max-message-bytes`, `--max-pending-calls`, `--summary`, then `--` server command.

**doctor:** `--workspace`, `--protocol openai|anthropic`, `--json`.

Unknown flags: your installed version differs; run `spec-agent wrap -h` and do not invent options.

---

## Z. Unsupported — STOP

Stop and say which row. Do not implement a new proxy.

- Client hardcodes `https://api.openai.com` / `api.anthropic.com` with no base-URL override
- GitHub Copilot, ChatGPT website, browser extensions
- OpenAI Responses **stateful** (`previous_response_id`, `conversation`)
- Tools that never appear on the next model HTTP request
- gRPC / WebSocket-only model transports
- Need for STE to *skip* or *simulate* a tool
- Need for OS sandboxing, multi-tenant SaaS, or TLS terminator in this process
- “Make Cursor/Claude/Codex faster” without a captured Chat Completions/Messages tool-result follow-up
- Rewriting tool output so a weak verifier matches
- `pip install spec-agent` (wrong package)

---

## Agent workflow (for the paste prompt)

1. Identify harness, version, protocol, tool transport. Quote evidence (config files, SDK constructors, env vars).
2. Select **exactly one** section A–F or Z.
3. Write the plan: files, commands, state path, rollback, how you will read counters.
4. Wait for approval.
5. Implement the smallest reversible change (usually **no code**, only a launch script).
6. Run pass-through, then one repeated read-only tool.
7. Report counters. If hits = 0, section V, then stop.

Do not add spec-agent as a required runtime import unless you chose [F](#f-in-process-python-engine).
