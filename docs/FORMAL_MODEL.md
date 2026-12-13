# Formal Model and Correctness Conditions

This note specifies the one-tool-step runtime, its cost-aware routing rule, and the assumptions behind accepted continuations. It is a conditional correctness argument—not a proof that a learned predictor is accurate or that any provider exposes transactional KV-cache semantics.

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
- `T_rb`: extra work after a miss, including corrected continuation and any provider restore cost
- `p`: probability the configured verifier accepts the prediction

The tool-call generation cost `T_c` is common to baseline and STE and is shown explicitly in the equations.

## 2. Sequential baseline

The sequential one-step latency is

\[
T_{seq} = T_c + T_e + T_r.
\]

The target waits for the real result before computing its continuation.

## 3. Speculative latency

Prediction and the real tool run concurrently; the target continuation starts after the predicted output is available. Define the common concurrent phase

\[
A = \max(T_e, T_s + T_{r,hat}).
\]

For a verified hit:

\[
T_{hit} = T_c + A + T_v + T_{oh}.
\]

For a miss, the speculative continuation is discarded and corrective work runs after verification:

\[
T_{miss} = T_c + A + T_v + T_{oh} + T_{rb}.
\]

These expressions omit queuing, provider scheduling, serialization, cancellation, resource contention, and distributional effects unless those are explicitly included in the measured terms.

## 4. Expected-cost break-even gate

For fixed point estimates of `T_e`, `T_s`, `T_r_hat`, `T_r`, `T_v`, `T_oh`, and `T_rb`, the sequential and expected speculative latencies are

\[
T_{seq} = T_c + T_e + T_r,
\]

\[
\mathbb{E}[T_{STE}] = T_c + A + T_v + T_{oh} + (1-p)T_{rb}.
\]

Therefore the exact point-estimate break-even condition is

\[
\boxed{\mathbb{E}[T_{STE}] < T_{seq}
\iff T_e + T_r - \max(T_e,T_s+T_{r,hat})
> T_v + T_{oh} + (1-p)T_{rb}.}
\]

This is the rule used by `AdaptiveSpeculationGate` with online per-tool estimates. In a stochastic deployment, replace the point estimates with the joint expectation

\[
\mathbb{E}\!\left[T_e + T_r - \max(T_e,T_s+T_{r,hat}) - T_v - T_{oh} - (1-V)T_{rb}\right] > 0,
\]

where `V` is the configured verifier's accept indicator. The terms can be correlated; multiplying marginal means or hit rate may be inaccurate. The current online gate is a practical point-estimate router, not a confidence-bound guarantee.

If `T_{r,hat}=T_r=R`, the gross hit-path saving before verification and orchestration cost is

\[
G = T_e+R - \max(T_e,T_s+R) = \min(R,T_e-T_s).
\]

Thus a fast tool with `T_e \le T_s` has non-positive gross savings even before miss cost. A confidence threshold can further require `p \ge \tau`. Fixed latency cutoffs such as 20ms or 100ms are deployment heuristics, not universal break-even constants.

### Derivation

The expectation has two outcomes. With probability `p`, time after the tool call is `A+T_v+T_oh`. With probability `1-p`, it is `A+T_v+T_oh+T_rb`. Taking their weighted sum gives `A+T_v+T_oh+(1-p)T_rb`. Subtracting that from the sequential remainder `T_e+T_r` yields the boxed inequality. No independence assumption is needed for the fixed point-estimate formula; the stochastic expression retains the joint expectation explicitly. ∎

### Illustrative point-estimate cases

These values illustrate the equation; they are not measured benchmark results.

- **Fast tool:** `T_e=4ms`, `T_s=15ms`, `R=450ms`, `p=0.8`, `T_v+T_oh=2ms`, `T_rb=450ms`. Gross saving is `min(450, 4-15)=-11ms`; expected saving is `-11-2-0.2(450)=-103ms`. The gate bypasses speculation.
- **Heavy tool:** `T_e=800ms`, `T_s=20ms`, `R=400ms`, `p=0.8`, `T_v+T_oh=2ms`, `T_rb=400ms`. Gross saving is `min(400,780)=400ms`; expected saving is `400-2-80=318ms`. The point estimate favors speculation.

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

For a hit probability `p`, a simple expected-latency expression is

\[
\mathbb{E}[T_{STE}] = T_c + p\,\mathbb{E}[A+T_v+T_{oh}\mid hit]
+ (1-p)\,\mathbb{E}[A+T_v+T_{oh}+T_{rb}\mid miss].
\]

The conditional expectations matter: hit rate may correlate with tool latency, output size, or model difficulty. Report hit/miss counts, percentiles, costs, and task quality alongside wall time.
