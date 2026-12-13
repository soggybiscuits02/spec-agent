# Transparent Proxy: Product Shape and Implementation Plan

## Recommendation

Keep `spec-agent` as an opt-in middleware around a harness the developer already uses. Do not create another agent UI or require a Python rewrite. The first useful product should be an **OpenAI-compatible Chat Completions proxy** with strict pass-through behavior, followed by a small `spec-agent wrap <command>` launcher for explicitly supported clients. Add Anthropic Messages and OpenAI Responses as separate protocol adapters only after their contract tests exist. Do not advertise `wrap <any-agent>` yet.

Phase A is implemented as a narrow OpenAI Chat Completions HTTP/1.1 pass-through, with `serve` and `wrap` commands. Stage 2 adds passive single-tool turn observation and one bounded, exact-match turn-ahead candidate lane; other protocol adapters and generalized harness compatibility remain out of scope. The separate `SpecAgentHTTPServer` remains an authenticated local gateway to the Python engine, not an upstream proxy.

## Correctness boundaries

A proxy can observe a client-managed tool loop without running the harness's tool. It cannot assume that every harness sends tool calls and results through the same HTTP interface:

- Provider protocols differ. Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses have different request bodies, tool-result representations, SSE events, and response framing. A Base URL environment variable is harness-specific and is not a universal compatibility switch.
- Some harnesses execute tools internally, use a different endpoint, or do not expose the raw tool result in a later request. Such calls must be pass-through and receive no speculation.
- An MCP stdio wrapper can observe MCP requests and responses, but does not by itself know which model continuation to prefetch. It is a later integration, not a substitute for a model API proxy.
- A proxy must never execute a tool. The harness remains the only tool executor. This avoids duplicate tool execution by this component, but does not make harness tools side-effect-free or provide OS isolation.
- A predicted output is not a correctness guarantee. The current lane compares outputs after the existing conservative `canonicalize_pytest_output` transform; that only removes a recognized successful pytest-summary duration. No conversation history is canonicalized. Any broader equivalence policy could change model input and requires explicit, separate tests.
- Cancellation closes the local speculative stream. It cannot guarantee that the remote provider stops inference or billing. Speculation can use additional inference even when no candidate is ultimately returned.
- A prefetched response is usable only when the continuation request can be matched to the same protocol, model, tools, generation settings, and conversation prefix. With stochastic decoding, a pre-generated continuation is a valid sampled response under compatible settings, not proof it is the exact continuation a non-speculative run would have sampled.
- Do not promise sub-millisecond TTFT, zero extra cost, automatic permission detection, or speedup before measuring the supported harness/provider combinations.

## Proposed first user experience

First ship an explicit command, not implicit harness detection:

```text
spec-agent serve --upstream https://provider.example/v1 --host 127.0.0.1 --port 8787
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

A simple MCP command wrapper may later be offered for transparent stdio forwarding/telemetry, but it must be described as an MCP transport wrapper. Do not claim it enables turn-ahead continuation prefetching unless there is a tested association between MCP results and the model request that consumes them.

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

Unsupported paths, malformed or oversized bodies, unknown event shapes, multiple/parallel tool calls in the initial slice, and missing correlation data all fall through to ordinary pass-through or a sanitized protocol error. Do not partially rewrite a request.

### 2. Turn/session association

Maintain a bounded, in-memory pending-prefetch table. A pending entry should include a random internal ID, an opaque conversation/request fingerprint, the exact parsed tool call, model and generation parameters, timestamps, bounded stream buffer state, and cancellation handle. Do not use raw prompts or API keys as map keys or log fields. Expire entries promptly and cancel them on disconnect, mismatch, timeout, capacity pressure, or shutdown.

The first implementation should support one eligible, client-managed tool call at a time. It should reject ambiguous parallel tool results rather than guessing how they map. If the next request cannot be unambiguously associated with the pending turn, forward it unchanged and cancel the orphaned prefetch.

### 3. Prefetch and reconciliation

After the upstream tool-call response has been safely observed, launch a candidate continuation using the same upstream account and a request cloned from the original with only the predicted tool result inserted. Preserve model, tool schemas, generation settings, and relevant headers. Bound concurrent prefetches, total buffered bytes, candidate completion tokens, and lifetime. A token budget is enforceable only where the selected provider adapter's output cap is honored.

On the next harness request:

1. Parse and associate the real tool result with its original tool call.
2. Compare the actual result byte-for-byte with the prediction in v1.
3. Verify the continuation request fingerprint matches the speculative request on every field other than the reconciled result and transport-only fields.
4. On a hit, return the candidate response using the selected provider protocol's valid status, headers, and SSE framing. Buffer only enough to validate response metadata and enforce a memory cap; once candidate bytes are sent to the client they cannot be retracted.
5. On a miss, close/cancel the candidate locally, record the miss, and send the original request upstream unchanged.
6. On any ambiguity or internal failure, fail open to the unmodified request. Do not emit candidate tokens before the result and request have been reconciled.

This design can reduce waiting after the harness submits the next request when the candidate is ready. It does not remove the time spent running the actual tool and does not imply the candidate will be ready before the harness's HTTP request arrives.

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

The proxy parses a bounded copy of strict Chat Completions JSON/SSE tool-call responses while forwarding original response bytes unchanged. It passively correlates the later tool-result request using auth fingerprint and `tool_call_id`, and records outcomes, observed harness gap, gate telemetry, and calibration observations in memory. Only one function tool call is accepted; other shapes abstain. Localhost tests cover cold-to-warm learning and split-by-transport SSE delivery indirectly. Broader parser-shape, disconnect, malformed-stream, and concurrent-session matrices remain to be added.

### Phase C — One exact-match prefetch lane (initial implementation present)

One selected prediction can launch a bounded candidate request after a tool-call response, subject to existing gate and episode budgets, a required completion cap, max concurrency, and a per-candidate SSE-body buffer cap. The proxy never executes a tool. It compares upstream path, request headers/envelope, exact message prefix, tool-call ID, and observed output (after the conservative pytest-output canonicalizer) before serving the candidate; a mismatch cancels it locally and sends the real request upstream. Localhost tests cover a cold-to-warm hit, replay of buffered bytes followed by live SSE, and an intervening tool-output mismatch. Broader tests for provider errors, disconnects, buffer overflow, expiry, shutdown, and concurrent conversations remain. Local cancellation does not prove provider-side compute or billing stopped, and the tests establish behavior—not end-to-end speedup.

### Phase D — CLI and one harness integration

The basic `serve` and `wrap` commands and console entry point are present. Remaining Phase D work is lifecycle/TTY testing (Ctrl-C and termination, startup failure cleanup, environment isolation, proxy shutdown) and validation against one specifically named harness/client version with an authorized endpoint. Do not infer compatibility from the existence of a Base URL setting.

### Phase E — Additional protocols and MCP

Add Anthropic Messages, OpenAI Responses, or MCP one at a time with separate adapters, schemas, and end-to-end contract tests. Track a compatibility matrix by harness version, endpoint, model, tool mode, streaming behavior, and auth mode. Keep unsupported combinations pass-through-only.

## Measurement protocol

Before reporting benefit, compare the same harness, model, tool approvals, prompts/tasks, generation settings, and provider region with proxy speculation off and on. Report end-to-end task quality/success, wall-clock completion, target and speculative token usage where actually returned, eligible/hit/miss rates, tool duration, prefetch readiness at the next request, memory/cancellation behavior, and the exact sample size. Tool-only local timings do not establish end-to-end speedup. No live benchmark should run without an authorized endpoint and configured credentials.

## Current repository status

The project has an engine, adaptive gate, Bayesian outcome model, calibration auditor, episode budgets, authenticated local engine gateway, and an experimental OpenAI Chat Completions proxy with `serve` and `wrap`. The proxy now observes strict single-function-tool turns and supports one bounded, exact-match continuation candidate lane with pass-through fallback. Localhost tests cover cold-to-warm learning, buffered-plus-live SSE replay, and mismatch cancellation. The proxy does not implement Anthropic Messages/OpenAI Responses, and no named harness/client compatibility or end-to-end speedup is established. Next steps are to expand failure/concurrency/resource-limit tests and validate against one specifically named harness/client version before making any compatibility claim.
