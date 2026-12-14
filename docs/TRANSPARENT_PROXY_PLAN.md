# Transparent Proxy: Product Shape and Implementation Plan

## Recommendation

Keep `spec-agent` as an opt-in middleware around a harness the developer already uses. Do not create another agent UI or require a Python rewrite. The first useful product is an **OpenAI-compatible HTTP proxy** with strict pass-through behavior and a small `spec-agent wrap <command>` launcher for explicitly supported clients. Chat Completions, Anthropic Messages, and stateless OpenAI Responses now have separate protocol adapters and localhost contract tests. The MCP stdio wrapper is a separate observation/learning transport, not an HTTP continuation proxy. Do not advertise `wrap <any-agent>` or named client compatibility without client-specific validation.

Phase A is implemented as a narrow HTTP/1.1 pass-through, with `serve` and `wrap` commands. Later stages added passive tool observation, one bounded exact-match candidate lane, session-prefix-scoped history rewrites, conservative envelope normalization, an Anthropic Messages adapter, and an idle prefetch reaper. Stage 4 adds bounded multi-tool batches only when every tool name is explicitly configured in `parallel_safe_tools`; generalized harness compatibility remains out of scope. The separate `SpecAgentHTTPServer` remains an authenticated local gateway to the Python engine, not an upstream proxy. A shared `TurnSpeculationController` now centralizes the gate/branch-width and candidate-verification policy seam used by both engine and proxy; transport parsing and history-commit behavior remain adapter-specific, so this is an incremental boundary rather than a unified orchestrator.

## Correctness boundaries

A proxy can observe a client-managed tool loop without running the harness's tool. It cannot assume that every harness sends tool calls and results through the same HTTP interface:

- Provider protocols differ. Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses have different request bodies, tool-result representations, SSE events, and response framing. The Responses adapter is limited to stateless `input` requests; requests using `previous_response_id` or server-managed `conversation` state are passed through without observation or speculation. A Base URL environment variable is harness-specific and is not a universal compatibility switch.
- Some harnesses execute tools internally, use a different endpoint, or do not expose the raw tool result in a later request. Such calls must be pass-through and receive no speculation.
- `spec-agent mcp-wrap` transparently relays newline-delimited MCP stdio and can learn correlated `tools/call` outcomes into an opt-in workspace-bound state file. It does not know which model request consumes a tool result and does not prefetch a continuation; it complements, but does not replace, the model API proxy. Shared predictions require the same workspace, state file, exact tool name/arguments, and compatible result text representation.
- A proxy must never execute a tool. The harness remains the only tool executor. This avoids duplicate tool execution by this component, but does not make harness tools side-effect-free or provide OS isolation.
- A predicted output is not a correctness guarantee. The current lane compares outputs after the conservative `canonicalize_pytest_output` transform, which removes only a recognized successful pytest-summary duration in supported plain-text or structured envelopes. On an accepted hit, a bounded LRU rewrites only a later historical tool-result string whose credential fingerprint, protocol, ordered tool-ID vector, and preceding-message prefix all match. This is a targeted transcript rewrite, not general history canonicalization, and does not guarantee a provider's opaque KV-cache behavior.
- Cancellation closes the local speculative stream. It cannot guarantee that the remote provider stops inference or billing. Speculation can use additional inference even when no candidate is ultimately returned.
- A prefetched response is usable only when the continuation request can be matched to the same protocol, model, tools, generation settings, and conversation prefix. With stochastic decoding, a pre-generated continuation is a valid sampled response under compatible settings, not proof it is the exact continuation a non-speculative run would have sampled.
- Do not promise sub-millisecond TTFT, zero extra cost, automatic permission detection, or speedup before measuring the supported harness/provider combinations.

## Proposed first user experience

First ship an explicit command, not implicit harness detection:

```text
spec-agent serve --upstream https://provider.example/v1 --host 127.0.0.1 --port 8787 \
  --parallel-safe-tool read_status --max-parallel-tools 4
```

Then, for a harness verified to support the configured endpoint override:

```text
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 my-agent
```

The later wrapper can shorten that to:

```text
spec-agent wrap --upstream https://provider.example/v1 -- my-agent --existing-args
```

`wrap` should inherit stdin/stdout/stderr and the terminal, forward signals, preserve the user's API key without logging it, reserve an ephemeral loopback port, set only the documented base-URL variable for the selected adapter, and shut the proxy down when the child exits. It must not guess a provider or silently rewrite unrelated environment variables. A persistent `serve` mode remains useful for IDEs that need a configured Base URL.

The separate MCP observation wrapper is invoked explicitly:

```text
spec-agent mcp-wrap --workspace . -- server-command --server-arg
```

It forwards JSON-RPC bytes without modifying protocol stdout, correlates bounded outstanding `tools/call` IDs, and records completed outcomes using the Git-visible workspace fingerprint. Its default Bayesian state file is private and workspace-path-isolated under the user's state directory; use `--state-file` to share an explicitly selected file with `spec-agent serve --workspace . --bayesian-state-file PATH`. This is an observation cache only: MCP cannot identify the target model request consuming a result, so no continuation is prefetched. Persistent state may contain tool arguments and outcomes; protect and retain it accordingly. Keep an explicit state file outside the fingerprinted workspace to avoid the state file changing its own workspace digest.

## Proxy architecture

### 1. Protocol adapter

Keep transport and protocol parsing separate. Each adapter owns:

- supported paths and methods;
- request parsing and a bounded request-body policy;
- response status/header handling;
- SSE event parsing while retaining the original upstream bytes for pass-through;
- tool-call identity and tool-result extraction;
- request fingerprinting and eligibility checks;
- client disconnect and upstream close behavior.

Unsupported paths, malformed or oversized bodies, unknown event shapes, tool batches over `max_parallel_tools`, batches containing any name outside the explicit `parallel_safe_tools` allowlist, and missing correlation data all fall through to ordinary pass-through or a sanitized protocol error. Do not partially rewrite a request.

### 2. Turn/session association

Maintain a bounded, in-memory pending-prefetch table. A pending entry should include a random internal ID, an opaque conversation/request fingerprint, the exact parsed tool call, model and generation parameters, timestamps, bounded stream buffer state, and cancellation handle. Do not use raw prompts or API keys as map keys or log fields. Expire entries promptly and cancel them on disconnect, mismatch, timeout, capacity pressure, or shutdown.

Single-tool turns remain supported. Parallel batches are eligible only for 2 through the configured maximum (default 4), when every tool is explicitly allowlisted as parallel-safe. The proxy maintains one pending joint candidate vector per batch, not a Cartesian product. It correlates the exact ordered tool-ID vector and preceding assistant/message prefix; reordered, missing, or ambiguous results cancel/bypass rather than guessing. Accepted-hit history rewrites are separately bounded in an LRU and commit atomically for the whole batch only after an all-hit response.

### 3. Prefetch and reconciliation

After the upstream tool-call response has been safely observed, launch a candidate continuation using the same upstream account and a request cloned from the original with only the predicted tool result inserted. Preserve model, tool schemas, generation settings, and relevant headers. Bound concurrent prefetches, total buffered bytes, candidate completion tokens, and lifetime. A token budget is enforceable only where the selected provider adapter's output cap is honored.

On the next harness request:

1. Parse and associate the real tool result with its original tool call.
2. For a batch, verify the exact ordered tool IDs and preceding envelope, then canonicalize and learn each observed result. The single joint candidate is accepted only if every result matches. The dependency-free joint lower bound is `max(0, sum(p_m^LCB) - (M - 1))`; the conditional-independence product `prod(p_m^LCB)` is a different, assumption-dependent comparison and is not used by the gate. Unknown shapes and failures are unchanged, while supported pytest timing/envelope differences normalize consistently.
3. Verify the continuation request fingerprint matches the speculative request on every field other than the reconciled result and transport-only fields.
4. On a hit, return the candidate response using the selected provider protocol's valid status, headers, and SSE framing. Buffer only enough to validate response metadata and enforce a memory cap; once candidate bytes are sent to the client they cannot be retracted.
5. On any partial batch mismatch, close/cancel the single joint candidate, record one wasted branch, commit no partial history rewrite, record the miss, and send the original request upstream unchanged.
6. On any ambiguity or internal failure, fail open to the real upstream request. Do not emit candidate tokens before the result and request have been reconciled.
7. After an accepted hit, retain the canonical tool content in a bounded LRU and rewrite that historical result on later requests only when auth fingerprint, protocol, exact ordered tool-ID vector, and preceding-message prefix match. The proxy cannot rewrite the harness's local memory or promise remote prefix-cache hits.

This is a turn-ahead observational proxy: the client remains the tool executor while the proxy observes a response and speculates on the continuation. It can reduce waiting after the harness submits the next request when the candidate is ready. It does not remove the time spent running the actual tool and does not imply the candidate will be ready before the harness's HTTP request arrives. Any byte-identical prompt-prefix property is a client-side request-construction invariant only; provider KV-cache reuse is not guaranteed.

### 4. Pass-through and security defaults

- Bind to `127.0.0.1`; do not default to `0.0.0.0`.
- Authenticate the local proxy or rely on a narrowly scoped local token; forward upstream credentials only to the configured upstream origin.
- Reject unexpected hosts, redirects to a different origin, unsupported transfer encodings, duplicate/conflicting framing headers, and oversized request/response bodies.
- Never log authorization headers, raw prompts, tool outputs, or speculative response content by default.
- Use bounded concurrency and memory, request/idle timeouts, connection-close cleanup, and sanitized client errors.
- Keep pass-through byte-preserving for eligible and ineligible requests except hop-by-hop transport headers that must be regenerated.
- An explicit upstream URL is required. A TLS-terminating local proxy to a remote HTTPS provider must validate certificates and must not forward credentials across redirects to another origin.

## Implementation phases and acceptance criteria

### Phase A — OpenAI Chat Completions pass-through (implemented)

`src/spec_agent/proxy.py` forwards only `POST .../chat/completions` to an explicitly configured upstream. It rejects unsupported request transfer encodings, caps request/header sizes and concurrency, preserves response body bytes (including SSE and chunked framing), streams with backpressure, and rejects redirects with a `Location` header so clients cannot blindly resend credentials to another origin. `spec-agent serve` and `spec-agent wrap` expose the pass-through; the wrapper injects only `OPENAI_BASE_URL` and inherits the child's terminal streams. Localhost socket tests cover streamed chunked SSE, API-key forwarding to the configured origin, request limits, unknown paths, and wrapper exit-code/environment behavior.

Not yet covered by that small test set: TLS certificate-failure behavior, client disconnect during a long response, malformed upstream framing matrix, idle timeout behavior, and compatibility against named real harness versions. Keep the feature labelled pass-through/experimental until those cases are tested.

### Phase B — Observe and learn, still pass-through (implemented narrowly)

The proxy parses bounded copies of strict Chat Completions and Anthropic Messages JSON/SSE tool-use responses while forwarding original response bytes unchanged. It passively correlates the later tool-result request using auth fingerprint, protocol, and tool-call identity, and records outcomes, observed harness gap, gate telemetry, and calibration observations in memory. Single-call and bounded multi-call function/tool-use blocks are parsed; unsupported event/block shapes abstain, and speculative parallel eligibility still requires the explicit safe-tool allowlist. Localhost tests cover both protocols, including Anthropic streamed tool-use assembly. Broader parser-shape, disconnect, malformed-stream, and concurrent-session matrices remain.

### Phase C — One exact-match prefetch lane (initial implementation present)

A single-tool response can launch up to the adaptive gate's selected top-K distinct posterior outcomes, bounded by `max-prefetch-branches` (default 1), the episode branch/token budgets, a required completion cap, max concurrency, per-candidate SSE-body cap, and `prefetch_ttl_ms` reaper. For an explicitly allowlisted multi-tool batch, exactly one top-1 joint outcome vector can launch one candidate request, subject to the Frechet lower-bound adaptive gate; the proxy does not form a Cartesian product across tools. The proxy never executes a tool. It compares protocol/path, request headers/envelope, exact message prefix, ordered tool IDs, and all observed outputs after conservative canonicalization before serving; mismatches cancel locally and use the real request. After an accepted hit, a bounded LRU can canonicalize the same historical tool-result content in later requests when its prefix scope matches exactly. Localhost tests cover cold-to-warm learning, buffered-plus-live SSE hits, mismatch cancellation, multi-branch bimodal recovery and exact sibling-branch accounting, t+2 history rewriting, Anthropic Messages tool-use/result SSE, and idle-prefetch expiry. Broader provider-error, disconnect, malformed-stream, and concurrent-conversation tests remain. Local cancellation does not prove provider compute or billing stopped; tests establish behavior, not end-to-end speedup.

### Phase D — CLI and one harness integration

`serve` and `wrap` support the two implemented wire formats; `wrap --protocol openai|anthropic|auto` selects the relevant Base URL environment variable(s), `--prefetch-ttl-ms` bounds idle work, and `--summary` emits aggregate counters to stderr at exit. Remaining work includes broader lifecycle/TTY testing and validation against one specifically named harness/client version with an authorized endpoint. Do not infer compatibility from the existence of a Base URL setting.

### Phase E — Additional protocols and MCP

Anthropic Messages and stateless OpenAI Responses now have separate adapters with localhost JSON/SSE contract tests for client-managed tool turns. Responses requests carrying `previous_response_id`/`conversation` state bypass observation and speculation. `mcp-wrap` is an independent newline-delimited JSON-RPC stdio relay with bounded ID correlation, byte-preserving forwarding, and optional workspace-fingerprinted Bayesian persistence. Expand parser-shape, error, server lifecycle, and named real-client coverage before advertising Codex CLI or any other harness compatibility. Track compatibility by client version, endpoint, model, tool mode, streaming behavior, state mode, and auth mode; unsupported combinations stay pass-through-only.

## Measurement protocol

`benchmarks/benchmark_proxy_live.py` is an opt-in live runner. It requires an explicit `--endpoint`, supports `--protocol openai|anthropic`, `--steps`, and `--mode passthrough|speculative|both`, and is not invoked by unit tests. Its local tool executor uses argument-vector subprocess calls with no shell and accepts only the exact read-only commands `git status`, `find`, and `pytest -q`. It reports round-trip latency, client-observed next-turn SSE TTFT, proxy hit/miss/abort counters, calibration diagnostics, and wasted-branch budget metrics as JSON. Review the endpoint and credentials before use; the live provider may incur charges.

Before reporting benefit, compare the same harness, model, tool approvals, prompts/tasks, generation settings, and provider region with proxy speculation off and on. Report end-to-end task quality/success, wall-clock completion, target and speculative token usage where actually returned, eligible/hit/miss rates, tool duration, prefetch readiness at the next request, memory/cancellation behavior, and the exact sample size. Tool-only local timings do not establish end-to-end speedup. No live benchmark should run without an authorized endpoint and configured credentials.

## Current repository status

The project has an engine, adaptive gate, Bayesian outcome model, calibration auditor, episode budgets, authenticated local engine gateway, HTTP/1.1 adapters for Chat Completions, Anthropic Messages, and stateless Responses, plus an MCP stdio observation wrapper. HTTP parallel batches require an explicit allowlist (default empty), obey `max_parallel_tools` (default 4), use one top-1 joint candidate, verify ordered IDs/envelopes, and rewrite history atomically only on all-hit. Workspace-bound persistent prediction state can be shared between `mcp-wrap` and the HTTP proxy when configured with the same workspace and state path. The opt-in live benchmark is not run by tests and makes no performance claim. Named Codex CLI/other harness compatibility and end-to-end speedup remain unestablished; more lifecycle, malformed-input, resource-limit, and real-client validation is required.
