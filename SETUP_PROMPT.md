# Paste this into Claude, Cursor, Aider, or any coding agent

Copy the block below into the agent that can see **your** harness repo. It must read [`setup.md`](https://github.com/soggybiscuits02/spec-agent/blob/main/setup.md) before it edits anything.

If the agent cannot fetch GitHub, paste the contents of [`setup.md`](setup.md) into the same chat first.

```text
Integrate spec-agent (Speculative Tool Execution) into this repository.

Read the canonical instructions before you plan or edit:
https://github.com/soggybiscuits02/spec-agent/blob/main/setup.md

If you cannot fetch that URL, stop and ask me to paste setup.md. Do not guess.

Hard rules:
1. First output a plan only: harness name and version, protocol (OpenAI Chat Completions / Anthropic Messages / MCP stdio / in-process Python / unsupported), exact files you would change, exact commands, rollback. Wait for approval. Do not edit yet.
2. Use only documented surfaces from setup.md: `spec-agent wrap`, `spec-agent serve`, `spec-agent mcp-wrap`, or in-process `SpeculativeAgentEngine`. No other integration.
3. Match the scenario in setup.md that fits this repo, including STOP cases. Do not claim Cursor, Claude Code, Aider, LangGraph, LangChain, Codex, OpenHands, or any named client is compatible unless that scenario says to try a specific command and how to verify.
4. spec-agent must not execute tools, change approvals, or mint credentials. Keep the existing tool loop. Never put API keys in code, git, prompts, logs, or config committed to the repo.
5. First integration: no `--parallel-safe-tool`, no clean_pass_summary, no counterfactual synthesis, `--max-prefetch-branches 1`.
6. Predictor state stays outside the git workspace. Call out the state path and that it stores tool names, arguments, and result text.
7. Do not claim speedup, quality improvement, KV-cache reuse, or provider-side cancellation. Success criteria: (a) the agent still works in pass-through, (b) `wrap --summary` / proxy counters show hits>0 on a second identical read-only tool with an unchanged workspace. If hits stay 0, follow setup.md “hits stay zero” and stop — do not invent a new adapter.
8. Add a one-command rollback (stop wrapping / unset base URL).
```
