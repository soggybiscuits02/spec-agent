# Production roadmap: from prototype toward v5

**Status:** engineering roadmap, not a release declaration. The repository is at `0.4.0` and remains an experimental research prototype. A version number does not confer production readiness; each phase needs its own compatibility and deployment gate.

## Implemented in this increment (still experimental)

- Preemptive local cancellation: start the real tool and prediction concurrently, launch candidate continuations only after predictions exist, compare as soon as the real result is available, cancel losers before correction, and expose cancellation-request latency.
- Bounded outcome trees: a predictor may implement `predict_outcomes(call, history, top_k)` and return `OutcomePrediction` values. The engine deduplicates identical target observations, concurrently continues at most the configured candidates, retains a matching branch, and corrects if no candidate matches. The OpenAI-compatible target can request a JSON outcome list for K>1, but model-reported probabilities are uncalibrated. `choose_branch_width` enumerates point-estimated K objectives for Bayesian posteriors when caller-provided compute-unit estimates are supplied; otherwise the core adaptive engine is capped at K=1.
- Experimental single-tool multi-candidate transparent proxy: `--max-prefetch-branches` bounds distinct candidate SSE streams, the adaptive gate chooses width, and the episode budget charges losing siblings and all branches on a miss. Bounded multi-tool turns remain one joint candidate; no Cartesian product is formed.
- Online categorical baseline: `BayesianOutcomeModel` observes actual outputs, uses a Dirichlet posterior over observed outputs plus an unknown category, and abstains on a cold/unsafe context. `WorkspaceFingerprint` hashes caller-declared files and evicts the previous contextual support when those files change.
- Live pipeline harness: `benchmarks/benchmark_pipeline.py` exercises real model endpoints and real repository tools in sequential, speculative, and adaptive modes. It includes branch and cancellation telemetry and has no artificial sleeps. It has **not** been run here because no endpoint/model credentials are configured.
- Formal timing model updated to reject the claim that preemptive misses can never be slower than sequential execution. The width selector now uses a one-sided Cantelli posterior lower bound when shared Dirichlet concentration is available; this is conditional on the stated posterior and does not establish frequentist calibration.
- Optional lifecycle/control-plane interface: configurable HTTP snapshot/abort/restore operations, with stream-cancellation abort requests when an SSE chunk exposes a request ID. The loopback test verifies only local request delivery, not backend scheduler/KV behavior.
- Optional workspace protections: Git-visible before/after checks for declared read-only subprocesses and a disposable directory-copy runner with explicit publish/discard. These are post-hoc detection and best-effort file sync, not an OS sandbox or globally atomic transaction.
- Early first-turn stream dispatch for explicitly marked safe tools: a balanced-object detector starts the tool, predictor, and candidate continuations while the target stream drains; the final complete tool call must equal the early call before the engine accepts the candidate. Invalid tails trigger local cancellation. This applies to `execute_step_speculative` and `execute_step_adaptive`; if adaptive routing selects sequential execution after a matching preflight, the engine reuses that result rather than invoking the tool twice.
- `CalibrationAuditor`: rolling multiclass Brier/surprise and selected-hit versus Cantelli-bound diagnostics, plus a per-tool Wilson-based fail-closed adaptive abstention trigger. Repeated-window checks are operational heuristics, not calibration proofs or sequentially valid tests.

These are API and algorithm increments—not a mathematical breakthrough or a validated production system. Unit-test fakes establish control-flow behavior only, not performance.

## v1: execution correctness and cancellation semantics

Before adopting in a service:

1. Validate the optional control-plane adapter against each exact supported server/version; measure client disconnect, abort acknowledgement, scheduler cancellation, KV-slot ownership/restore, and token accounting independently. The generic HTTP hook and localhost request test are plumbing, not a server integration. Do not equate `Task.cancel()` or HTTP success with remote cancellation.
2. Add structured per-request traces, deadlines, cancellation-safe cleanup, bounded concurrency, error taxonomy, and shutdown semantics.
3. Run the real pipeline on representative tool/model tasks with enough repetitions for paired confidence intervals, p50/p95/p99, miss-conditioned latency, tokens/cost, and task-quality comparisons. Keep a sequential baseline and report all misses.
4. Stress tests should include predictor errors, tool timeouts, model timeouts, caller cancellation, simultaneous completion races, and process shutdown.

**Exit gate:** correctness under fault injection; no leaked tasks; provider cancellation behavior documented per adapter; no performance claims until real, replicated measurements exist.

## v2: multi-outcome inference

The core engine and single-tool proxy can now bound candidate width with `max_speculative_branches` / `--max-prefetch-branches`. The OpenAI-compatible model may still provide self-reported, uncalibrated probabilities. Production work must establish calibrated candidate probabilities or robust abstention, queue-aware admission, complete duplicate-state/residual-mass handling, and a cost/quality comparison against K=1. The proxy reserves and charges local episode branch budgets, but deployment evaluation must still measure GPU/token amplification and avoid assuming remote cancellation saves resources.

**Exit gate:** measured reduction in end-to-end latency or a justified quality/cost tradeoff on uncertainty-heavy real tasks, with no assertion that every additional branch helps.

## v3: mutation safety and isolation

The runtime still executes a real tool once and only rolls back conversation history; it does not automatically wrap engine steps in filesystem transactions or undo filesystem/network/DB effects. `WorkspaceIntegrityGuard` checks declared read-only subprocesses before and after execution; `IsolatedToolRunner(read_only_tools=...)` takes this zero-copy path, while mutating tools use `WorkspaceSandbox` copies by default with explicit opt-in file sync. These helpers are not an OS security boundary, do not constrain network/home access, and multi-file publish is not crash-atomic. Do not enable speculative follow-up mutations in a shared workspace based on these helpers alone. Production work still needs capability-limited execution, read/write/network policies, resource quotas, process-tree kill, audit logs, concurrent-writer protection, and crash-recovery tests. Do not advertise overlay/CoW complexity without measurements.

**Exit gate:** adversarial escape tests, crash recovery, concurrent writer tests, and documented limitations for non-filesystem side effects.

## v4: streaming and inference-runtime integration

The target adapter has opt-in SSE streaming, explicit stream closure on cancellation, TTFT/chunk telemetry, bounded payloads, and local socket tests. An experimental first-turn early-dispatch path detects a closed arguments object and overlaps tool, predictor, and candidate-continuation work with the remaining target stream only for executors that declare safe tool names. It verifies the completed call before accepting the candidate and cancels pending local work on corruption; an already completed tool action cannot be undone. This is integrated into both speculative and adaptive engine paths. Adaptive sequential fallback reuses the completed matching preflight result. Provider behavior is not established by loopback tests. Further work needs provider-specific parser contracts, authorization validation, backpressure, cancellation acknowledgement/accounting, and compatibility tests.

A generic `BackendLifecycleHook` and configurable HTTP adapter now send snapshot/abort/restore requests, but there is no version-pinned native vLLM/SGLang/llama.cpp integration, automatic engine snapshot/restore, cache ownership/isolation, branch lifecycle, or provider-side measurement. Verify each backend endpoint, request-ID mapping, KV-slot semantics, and eviction behavior against its exact version. Prefix-cache counters are not KV rollback. Do not promise deterministic GPU cancellation or pointer-reset complexity until an engine API and implementation have been verified.

**Exit gate:** provider compatibility matrix and integration tests against supported engine versions; correct behavior when cache reuse or cancellation is unavailable.

## v5: service/proxy and online model

A transparent OpenAI/MCP proxy is a distinct security product, not a thin wrapper around the current engine. It needs authentication, TLS/deployment guidance, tenant isolation, rate/cost limits, request/response redaction, tool authorization, audit retention policy, SSRF protections, protocol conformance, observability, and fail-open/fail-closed controls. Do not claim compatibility with LangGraph/OpenHands/Claude Code/Cursor without their explicit integration and permission model.

The Bayesian model can now opt into atomic JSON persistence and a Git-visible workspace digest. POSIX persistence files use owner-only mode bits; Windows has no portable POSIX-equivalent chmod, so file access depends on the inherited ACL of the selected state directory, which must be kept user-private. It is neither a general hierarchical world model nor an automatically calibrated predictor. Production work still needs stronger privacy/retention controls, live multi-process synchronization semantics, complete dependency discovery (Git ignores environment/external state), drift handling, minimum evidence thresholds, calibration and abstention, resource-aware selection, and benchmarked comparisons to exact replay and small models.

**Exit gate:** security review, protocol certification, production SLOs, load/failure tests, privacy review, cost controls, and externally reproducible real-agent benchmark results.

## Mathematical claims: what can and cannot be claimed

The valid conditional statement is that, if two candidate observations map to the same deterministic canonical target input under equal prompt/model configuration, then a deterministic target produces the same continuation (or the same distribution for a stochastic target). This says nothing by itself about whether the abstraction preserves task-relevant information.

Preemptive cancellation can remove local waiting for a doomed continuation after a mismatch is available. A miss still waits for prediction if the tool finishes first, incurs verification/orchestration costs, and may not stop remote provider work. Therefore it is false without additional assumptions that miss latency is always bounded by sequential latency plus roughly one millisecond. Multi-branch prediction changes hit probability and resource cost; it does not establish that every realized result appears in the selected tree. A Bayesian posterior is a model conditional on its support and assumptions, not a frequentist guarantee or a theorem about agent quality.

## Version policy

Keep the package version at `0.4.0` until the public API and runtime semantics stabilize. Release `1.0.0` only after the v1 correctness gates and documented compatibility contract are satisfied. `5.0.0` should denote a service-level API with security, deployment, compatibility, and benchmark evidence—not merely the existence of an experimental tree predictor.
