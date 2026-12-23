# Formal Model and Correctness Conditions

This note specifies the one-tool-step runtime, its cost-aware routing rule, and the assumptions behind accepted continuations. It is a conditional correctness argument—not a proof that a learned predictor is accurate or that any provider exposes transactional KV-cache semantics. Distributional losslessness, JSON/prefix lossiness, the extra-tool vs extra-model dichotomy, and positioning versus SWAN/SPORK/Leviathan are in [THEORY.md](THEORY.md).

## 1. Definitions

Let `h` be the committed conversation history and let `c` be a tool call selected by target policy `F`. The environment returns `o = E(c, s)`, where `s` is external environment state. A world model returns a prediction `o_hat = W(c, h)`. The target continuation is `r = F(h || c || o)`.

For strings, exact verification compares `o_hat == o` byte-for-byte at the Python string level. JSON verification compares parsed JSON values (with type distinctions); prefix verification accepts only when `o_hat` is a prefix of `o`. Semantic verification requires a caller-supplied comparator. The policy is part of the system definition: a permissive policy changes the accepted set and weakens any equivalence conclusion.

Times measured after the tool call has been generated:

- `T_e`: real environment/tool latency
- `T_s`: prediction latency
- `T_r_hat`: speculative target continuation latency
- `T_r`: corrected target continuation latency
- `T_v`: verification and commit overhead
- `T_oh`: orchestration/scheduling overhead not already included in measured stages
- `C_eff`: local cancellation delay if a mismatch is detected while a candidate task is still pending; remote cancellation is not assumed
- `p`: probability the configured verifier accepts at least one enumerated prediction

The tool-call generation cost `T_c` is common to baseline and STE and is shown explicitly in the equations.

## 2. Sequential baseline

The sequential one-step latency is

\[
T_{seq} = T_c + T_e + T_r.
\]

The target waits for the real result before computing its continuation.

## 3. Preemptive speculative latency

The runtime starts prediction and the real tool concurrently. The speculative target continuation starts only after a prediction is available. If the real observation becomes available while that continuation is still pending, the verifier runs immediately; on a mismatch the local continuation task is cancelled before corrected reasoning starts.

Let

- `D = max(T_e, T_s)`: earliest time both the real observation and prediction are available;
- `C_eff`: cancellation delay if the candidate continuation is still running at `D`, otherwise zero;
- `T_r_hat`: candidate continuation duration;
- `T_r`: corrected continuation duration;
- `T_v + T_oh`: verification and orchestration overhead.

A verified hit has latency

\[
T_{hit}=T_c+\max(T_e,T_s+T_{r,hat})+T_v+T_{oh}.
\]

A miss has latency, under this stage model,

\[
T_{miss}=T_c+D+\mathbf{1}[T_s\le T_e<T_s+T_{r,hat}]C_{eff}+T_v+T_{oh}+T_r.
\]

When the tool finishes before the prediction, a known mismatch can avoid launching the speculative continuation altogether. If the candidate finishes before the tool, it cannot be cancelled, but it does not add wall-clock wait beyond the tool completion in this model. These equations omit shared-provider queueing, compute contention, request billing, serialization, tool side effects, and cancellation that fails to propagate beyond the local task. In particular, cancelling an asyncio task does **not** prove the remote inference server stopped generation.

### Early first-turn tool-call streaming

For a streaming target whose executor explicitly marks the selected tool safe for early dispatch, the adapter detects a balanced top-level JSON object in the fragmented function-arguments string, parses it strictly, and starts the real tool and predictor before the first target SSE stream reaches `[DONE]`. Once predictions arrive, candidate continuations may also start while that stream drains. No history is committed until the full stream parses, reports `finish_reason="tool_calls"`, and yields a final `ToolCall` equal to the early call. Invalid trailing bytes or a different call cancel pending local preflight/continuation tasks; a completed early read-only operation cannot be undone, so the safety declaration matters.

Let `T_prefix` be time to the closing brace of the complete arguments object, `T_tail` the time from that point to validated stream completion, and `T_s` prediction duration from the early-dispatch point. Let `T_e` be real-tool duration from that point, `T_{r,hat}` candidate continuation duration, and `T_v` final stream/call verification overhead. On a verified hit, the idealized latency from target request start is

\[
T_{early,hit}=T_{prefix}+\max(T_{tail},T_e,T_s+T_{r,hat})+T_v.
\]

This is an overlap model, not a performance claim. It assumes independent concurrent requests, a valid final stream, and no queueing/serialization penalties. A valid miss additionally waits for local cancellation and corrected continuation; an invalid stream has no usable tool call and is aborted rather than treated as a successful agent step. The implementation enables this path in `execute_step_speculative` and `execute_step_adaptive` when the target exposes `call_with_early_dispatch` and the executor advertises `early_dispatch_safe_tools`. Adaptive routing reuses a completed, validated early result when the gate chooses sequential execution, avoiding a duplicate tool invocation; invalid/mismatched final calls still cancel local work. Never classify a mutating operation as early-safe merely to reduce latency.

## 4. Expected-cost break-even gate

For fixed estimates and an acceptance probability `p`, the expected latency is

\[
\mathbb{E}[T_{STE}]=pT_{hit}+(1-p)T_{miss}.
\]

Equivalently, after cancelling the common tool-call generation term,

\[
\mathbb{E}[T_{STE}]<T_{seq}
\iff T_e+T_r >
 p\max(T_e,T_s+T_{r,hat})
 +(1-p)\left(D+C_{eff}+T_v+T_{oh}+T_r\right)
 +p(T_v+T_{oh}).
\]

Here `C_eff` is zero outside the cancellation window and should be estimated from traces, not assumed to be one millisecond. The implementation's adaptive gate uses a simplified per-tool point estimate of these terms. It is a routing heuristic, not a statistical guarantee; production calibration should retain per-request traces, model queue/load, actual cancellation outcomes, and correlated hit/miss latency.

Preemptive cancellation can reduce **wasted candidate work** and can avoid waiting for a long candidate continuation after a mismatch. It does **not** imply that a miss is never slower than sequential execution. For example, if `T_s > T_e`, detection waits for the predictor; verification/orchestration add overhead; and a remote provider may continue generating after local cancellation. Even when `T_s \le T_e`, positive verification and orchestration costs can make a miss slightly slower than the sequential path. A no-worse-than-sequential bound would require additional assumptions and a fallback mechanism with bounded detection, cancellation, and correction costs; those are not established here.

If `T_{r,hat}=T_r=R`, the gross hit-path saving before verification and orchestration is

\[
G=T_e+R-\max(T_e,T_s+R)=\min(R,T_e-T_s).
\]

Thus a fast tool with `T_e\le T_s` has non-positive gross hit-path savings even before overhead. A confidence threshold can further require `p\ge\tau`. Fixed latency cutoffs are deployment heuristics, not universal break-even constants.

### Illustrative point-estimate cases

These values illustrate the equations; they are not measured benchmark results.

- **Fast tool:** `T_e=4ms`, `T_s=15ms`, `T_r_hat=T_r=450ms`, `p=0.8`, `T_v+T_oh=2ms`. The candidate is not launched until the prediction arrives; both hit and miss estimates are `467ms`, versus `454ms` sequential. The point estimate disfavors speculation.
- **Heavy tool:** `T_e=800ms`, `T_s=20ms`, `T_r_hat=T_r=400ms`, `p=0.8`, `T_v+T_oh=2ms`. The hit estimate is `802ms`, the miss estimate is `1202ms` (candidate finished before the tool in this simplified case), and expected latency is `882ms`, versus `1200ms` sequential. This is illustrative only; it assumes no contention or provider-side cost effects.

Actual benchmark data must replace these illustrative inputs before drawing deployment conclusions.

## 5. Conditional output-equivalence proposition

**Proposition (one-step continuation equivalence).** Suppose all of the following hold:

1. The real tool call is executed exactly once, and its observable state transition is the same as in the sequential baseline.
2. The verifier accepts only when `o_hat` equals `o` under the exact representation consumed by the target (not merely a lossy semantic relation).
3. The target is a deterministic function of the full history and has no hidden mutable state that differs between speculative and sequential calls.
4. The speculative and sequential target calls use the same model version, system prompt, decoding configuration, and complete context.
5. Tool output formatting and ordering are deterministic, and no concurrently modified environment state affects later steps.

Then, whenever verification accepts, the committed one-step history and target continuation equal those of sequential execution.

**Proof.** Both executions begin with the same `h` and use the same generated `c`. By assumption 2, an accepted prediction is the same target input `o` as the real result. Hence both continuation calls receive the identical sequence `h || c || o`. By assumptions 3 and 4, applying the same deterministic target function to identical inputs yields the same `r`. The committed transcript is consequently identical. Assumption 1 ensures no divergent side effect was introduced by the speculative path. This establishes the one-step claim. Applying the argument inductively establishes equality for later steps only while assumptions 1–5 continue to hold. `spec-agent` does not establish these assumptions for arbitrary providers or tools.

### Why output equality alone is insufficient

Equal tool strings cannot control nondeterministic model sampling, hidden provider caches, unrecorded system state, timestamps, or side effects. Prefix, parsed-JSON, and callback-based semantic policies can accept outputs that are not identical target inputs. A callback that merely returns `True` does not canonicalize the target context. The runtime makes no unconditional task-quality or zero-degradation claim.

### Abstract State Verification (ASV)

Let an application define an extractor

\[
\alpha: \mathcal{O} \rightarrow \mathcal{S},\qquad
\alpha(o)=\langle exit\_code, schema\_signature, semantic\_payload\rangle,
\]

and a deterministic canonical serializer `enc`. For the bundled pytest projection, define

\[
\mathcal{C}(o)=\begin{cases}
\text{remove recognized summary duration} & \text{if exit}=0\text{ and a passing summary is parsed},\\
o & \text{otherwise},
\end{cases}
\qquad
\alpha^*(o)=\langle exit(o), schema(o), \mathcal{C}(o)\rangle.
\]

Define the equivalence relation

\[
o_1 \sim_\alpha o_2 \iff \alpha(o_1)=\alpha(o_2).
\]

The `abstract` verifier requires an extractor that returns an `AbstractToolState`. Importantly, the engine passes `enc(α(o_hat))` to the speculative target continuation and `enc(α(o))` to both the sequential and corrective target continuations. It does not pass the original raw output in ASV mode. The benchmark's opt-in pytest projection removes only the trailing duration on a recognized successful summary line. All other passing-run stdout/stderr is retained. On any nonzero exit or unrecognized/failed summary, the projector is the identity and the full raw diagnostic output is preserved.

**Proposition (policy-input equivalence under ASV).** If the extractor is deterministic, `o_hat ~_α o`, the prior history and tool call are equal, and both branches use the same target model and configuration, then the target receives identical serialized prompts in the speculative and real-output branches. Therefore their next-token probability distributions are equal, assuming the target's distribution is a function only of that prompt and configuration. If decoding is deterministic, the generated continuation is equal as well.

**Proof.** By the equivalence assumption, `α(o_hat)=α(o)`. Deterministic canonical serialization gives `enc(α(o_hat))=enc(α(o))`. The engine appends these equal strings to the same prior history and tool-call record, so the complete model prompts are identical. A prompt-conditioned target policy under equal configuration therefore defines the same probability distribution over next tokens and, by autoregressive induction, the same distribution over continuations. A deterministic decoder returns the same continuation. ∎

This proposition is about **policy-input/distribution invariance relative to the same canonicalized sequential pipeline**, not equivalence to an unnormalized legacy agent and not semantic correctness. It does not prove that `α` preserves every fact needed for a task, that the abstract state is true, or that task reward is unchanged. A faulty or lossy extractor can erase relevant evidence. The included pytest projection preserves counts, warnings, failures, and all other output but deliberately drops the recognized successful-summary duration; use it only if the target should not condition on that timing. The checked-in canonical-match result is one replay-cache trace, not a general acceptance-rate estimate. The conservative failure identity protects diagnostics but may produce misses when volatile text differs on failures.

The exact-output theorem above remains a special case when `α` is the identity. For JSON, prefix, or callback-only semantic checks, equivalent verifier outcomes alone are insufficient unless both branches also feed the same canonical observation to the target.

## 6. Prefix caching is not KV rollback

Some inference engines offer automatic prefix caching. When the serialized prompt token prefix is identical, the relevant blocks remain resident, and requests reach a compatible cache shard, a subsequent request may reuse cached prefix computation and prefill only the changed suffix. This is a provider optimization, not a transaction supplied by this library. It may be disabled, evicted, tokenization- or block-boundary-sensitive, or unavailable across replicas. An HTTP `prompt_cache_key` or cache-enable option is endpoint-specific and cannot be assumed portable.

The OpenAI-compatible adapters record `prompt_tokens_details.cached_tokens` or a compatible counter when a response exposes it. Such counters are useful telemetry, but do not alone prove that the exact speculative fork prefix was reused, that the cache was pinned, or that rollback complexity is `O(|O_real|)`. Establishing that claim requires controlled provider instrumentation and a prefill/cache-hit comparison. `SpeculativeMemory` currently tracks Python history only; no hardware KV-cache rollback is implemented.

## 7. Expected latency under random outcomes

For a single candidate and a hit indicator `V`, the correct expectation should retain conditional latency distributions:

\[
\mathbb{E}[T_{STE}] = T_c + \Pr(V=1)\,\mathbb{E}[\max(T_e,T_s+T_{r,hat})+T_v+T_{oh}\mid V=1]
+ \Pr(V=0)\,\mathbb{E}[D+C_{eff}+T_v+T_{oh}+T_r\mid V=0],
\]

where `D=max(T_e,T_s)` and `C_eff` is zero unless a candidate is still active when a mismatch is detected. Tool latency, predictor confidence, candidate latency, and acceptance can be correlated; marginal averages multiplied by a global hit rate need not be valid. Report trace-level hit/miss data, p50/p95/p99 latency, cancellation requests and acknowledgments, resource use, inference cost, and task quality.

For a top-`K` outcome set, let `q_k` be the supplied posterior mass that the real abstract state matches branch `k`, and let `q_0=1-Σq_k` be residual mass not covered by the candidates. Branches are not independent successes: at most one canonical state matches a given real observation. The implementation's width selector enumerates the point-estimate objective

\[
J(K)=P_K H_K+(1-P_K)M_K+\lambda\sum_{j=1}^{K}c_j,
\qquad P_K=\sum_{j=1}^{K}q_j,
\]

For this implementation's stage estimator, define `κ(K)=1+α(K-1)`, `D=max(T_e,T_s)`, `W=T_s+κ(K)T_{r,hat}`, and `I_K=1` iff `T_s≤T_e<W`. Let `C` be the estimated local cancellation latency and `O=T_v+T_oh`. Then

\[
H_K=\max(T_e,W)+O+I_K(K-1)C,\qquad
M_K=D+T_r+O+I_KKC.
\]

The factors `(K-1)` and `K` are conservative linear estimates for tearing down losers on a hit or all active branches on a miss; real async closes occur concurrently and actual wall time/resource cost must be measured. `c_j` is caller-supplied compute work for branch `j`, and `λ` converts those units into latency-equivalent cost. For candidates with a shared Dirichlet concentration `A`, the implementation applies the one-sided Cantelli lower bound `L_K=max(0,P_K-√(P_K(1-P_K)/(A+1))√((1-δ)/δ))` to the hit mass (default `δ=0.05`). If `P_K` is a random variable under the supplied Dirichlet posterior with this mean and variance, Cantelli's inequality gives `Pr(P_K ≥ L_K) ≥ 1-δ` (for an unclamped positive deviation; clamping at zero preserves the bound because probabilities are nonnegative). This is a conservative posterior concentration statement conditional on the Dirichlet model, not a frequentist calibration guarantee or an exact Beta quantile. For predictors without concentration metadata, the selector uses the supplied point mass without an uncertainty bound. `CalibrationAuditor` records multiclass Brier score and clipped negative log-likelihood (surprise), plus rolling selected-set hit rates against supplied Cantelli bounds. It can trigger a per-tool fail-closed adaptive abstention when a Wilson lower bound on the observed hit rate falls below the average supplied bound after a minimum window. This is a repeated-look operational alarm—not a sequentially valid test, proof of calibration, or proof of distribution shift. Optional auditor persistence stores score records without raw outcome strings in a private atomic JSON file bound to a caller-supplied workspace digest; a digest change invalidates those audit records. This is separate from `BayesianOutcomeModel`'s existing opt-in atomic posterior-count persistence, also keyed by caller-provided context fingerprints. `K=0` is sequential; if posterior inspection already ran, its measured selection time is added to that route's cost too. The engine chooses the enumerated width with the lowest objective, not a greedy marginal rule. This is optimal only for the specified point estimates and objective, not for the unknown real latency/resource distribution. Model-reported probabilities that are not calibrated, unmeasured branch costs, shared-server queues, and cancellation/resource correlation invalidate any claim of globally optimal `K`.

A useful benchmark must include the concurrent cost of launching up to `K` target continuations, cancellation of losing branches, provider billing, and the correction path for `q_0`. A larger `K` can improve coverage while making inference cost and contention worse; no monotone latency improvement follows from adding branches.

The bundled Bayesian categorical predictor is deliberately limited to observed output strings under an exact call key and caller-provided workspace fingerprint. Its Dirichlet posterior describes frequency under the model's selected support plus an unknown category; it is not a guarantee that outcomes are exchangeable, stable, calibrated, or task-sufficient. `GitWorkspaceFingerprint` hashes HEAD, tracked diffs, and non-ignored untracked file contents, but not ignored files, environment variables, external services, or all submodule runtime state. Optional JSON persistence is atomic and uses restrictive file modes, but its contents may include sensitive arguments/output and require user-controlled retention. Production use requires representative calibration, multi-process consistency semantics, a privacy policy, resource budgets, and validation of the dependency set.

The optional `HttpBackendLifecycleHook` is a transport adapter for caller-configured snapshot/abort/restore endpoints. Its local HTTP test verifies request payloads and ordering only. The engine does not automatically snapshot or restore remote KV state; the OpenAI-compatible target requests an abort only when cancellation occurs and the stream exposed a request ID. Endpoint acknowledgement is not evidence of GPU scheduler cancellation, freed memory, token-billing changes, or exact cache restoration. Likewise, `WorkspaceIntegrityGuard` detects Git-visible changes after a declared read-only subprocess but cannot prevent or roll them back. `WorkspaceSandbox` and `IsolatedToolRunner` discard changes by default and can explicitly sync files after success; they are not OS security boundaries or crash-atomic multi-file transactions, and they do not isolate network or external side effects.


## 8. Turn-ahead observational proxy and parallel tool batches

The HTTP proxy is an observational, turn-ahead coordinator: it observes an assistant tool-call response, predicts candidate tool observations, and may issue one continuation request while the client independently executes its tools. The proxy never executes or authorizes tools. Parallel prefetch is disabled unless the operator explicitly supplies `parallel_safe_tools`; no safety is inferred from tool names, schemas, or model output. A batch is eligible only for 2 through `max_parallel_tools` calls (default 4), all names allowlisted, an eligible streaming request, and bounded completion limits. Oversized or otherwise unsupported batches fall through to the real upstream request.

For a batch of size $M$, let $p_m^{\mathrm{LCB}}$ be the supplied lower confidence bound for the marginal canonical-outcome probability of call $m$. Where the marginals come from posterior uncertainty bounds, the implementation allocates `parallel_failure_delta / M` to each marginal bound before combining them; that union-bound budget is conditional on the stated per-marginal uncertainty model and is not a calibration guarantee. Without a dependence assumption, the gate uses the Boole/Fr\'echet lower bound

\[
P(\text{all }M\text{ match}) \geq \max\left(0,\sum_{m=1}^{M}p_m^{\mathrm{LCB}}-(M-1)\right).
\]

This is the joint hit-mass input to the adaptive break-even gate. Under a separately stated conditional-independence assumption only, one could instead use $\prod_{m=1}^{M}p_m^{\mathrm{LCB}}$; independence is not presumed and this product is not the default gate. Candidate branching is bounded to one top-1 joint outcome vector, not a Cartesian product of per-call alternatives.

On the following client request, the proxy verifies the complete ordered tool-ID vector, the preceding assistant/message prefix, the request envelope, and each canonicalized observed result. It learns each individually correlated result, but serves the speculative continuation only if every call's canonical outcome and all request identity checks match. A partial mismatch is a full batch miss: cancel the candidate locally, charge at most one wasted branch for the single joint candidate, do not commit any session-history rewrite, and forward the request upstream. Session rewrites are committed atomically for the entire ordered batch only after an all-hit response is served. Reordered or missing IDs cannot be guessed into a match and bypass speculation.

A session rewrite that preserves byte identity of a client's prompt prefix is a client-side request-construction invariant only. It is not evidence that a provider reused a KV cache or any server-side prefix state. Provider KV-cache reuse is not guaranteed: cache availability, tokenization, residency, routing, and accounting are provider-specific and opaque to this proxy. The implementation's structural request fingerprints and bounded rewrites establish only its own conservative association checks.
