# Formal Model and Correctness Conditions

This note specifies the one-tool-step runtime. It is a conditional correctness argument for the control flow, not a proof that a learned predictor is accurate or that any provider exposes transactional KV-cache semantics.

## 1. Definitions

Let `h` be the committed conversation history and let `c` be a tool call selected by target policy `F`. The environment returns `o = E(c, s)`, where `s` is the external environment state. A world model returns a prediction `o_hat = W(c, h)`. The target continuation is `r = F(h || c || o)`.

For output strings, exact verification in this implementation compares `o_hat == o` byte-for-byte. JSON verification compares parsed JSON values (with type distinctions); prefix verification accepts only when `o_hat` is a prefix of `o`. The JSON and prefix modes are explicitly more permissive and do not imply identical serialized target context. The policy is part of the system definition: a permissive policy changes the accepted set and weakens the conclusion below.

Times measured after the tool call has been generated:

- `T_e`: real environment/tool latency
- `T_s`: prediction latency
- `T_r_hat`: speculative target continuation latency
- `T_r`: corrected target continuation latency
- `T_v`: verification and commit overhead

The tool-call generation cost `T_c` is common to baseline and STE and is shown explicitly in the equations.

## 2. Sequential baseline

The sequential one-step latency is

\[
T_{seq} = T_c + T_e + T_r.
\]

The target waits for the real result before computing its continuation.

## 3. Speculative latency

Prediction and the real tool run concurrently; the target continuation starts after the predicted output is available. For a verified hit:

\[
T_{hit} = T_c + \max(T_e, T_s + T_{r,hat}) + T_v.
\]

For a miss, the speculative continuation is discarded and a corrected continuation runs after verification:

\[
T_{miss} = T_c + \max(T_e, T_s + T_{r,hat}) + T_v + T_r.
\]

These expressions omit queuing, provider scheduling, serialization, cancellation, and resource contention. Those costs must be measured in a deployment benchmark.

### Hit-path latency benefit

Assume equal continuation durations `T_r_hat = T_r = T_r0`, no verification overhead, and no resource contention. Then

\[
T_{seq} - T_{hit}
= T_e + T_{r0} - \max(T_e, T_s + T_{r0})
= \min\bigl(T_{r0}, T_e-T_s\bigr).
\]

**Proof.** If `T_e >= T_s + T_r0`, the maximum is `T_e` and the difference is `T_r0`. Otherwise the maximum is `T_s + T_r0` and the difference is `T_e - T_s`, which may be negative when the prediction finishes after the tool. Combining these cases gives `min(T_r0, T_e-T_s)`. With verification overhead, subtract `T_v` from the net benefit. The non-negative amount of tool wait hidden is at most `min(T_r0, max(0,T_e-T_s))`, but speculation can still make the overall step slower if its overhead exceeds that amount. Therefore speculation does not guarantee a speedup: a slow predictor, short tool, or expensive verifier can erase it.

## 4. Conditional output-equivalence proposition

**Proposition (one-step continuation equivalence).** Suppose all of the following hold:

1. The real tool call is executed exactly once, and its observable state transition is the same as in the sequential baseline.
2. The verifier accepts only when `o_hat` is equal to `o` under the exact representation consumed by the target (not merely a lossy semantic relation).
3. The target is a deterministic function of the full history and has no hidden mutable state that differs between speculative and sequential calls.
4. The speculative and sequential target calls use the same model version, system prompt, decoding configuration, and complete context.
5. Tool output formatting and ordering are deterministic, and no concurrently modified environment state affects later steps.

Then, whenever verification accepts, the committed one-step history and target continuation equal those of sequential execution.

**Proof.** Both executions begin with the same `h` and use the same generated `c`. By assumption 2, an accepted prediction is the same target input `o` as the real result. Hence both continuation calls receive the identical sequence `h || c || o`. By assumptions 3 and 4, applying the same deterministic target function to identical inputs yields the same `r`. The committed transcript is consequently identical. Assumption 1 ensures no divergent side effect was introduced by the speculative path. This establishes the one-step claim. Applying the argument inductively establishes equality for later steps only while assumptions 1–5 continue to hold. `spec-agent` does not establish these assumptions for arbitrary providers or tools.

### Why output equality alone is insufficient

Equal tool strings cannot control nondeterministic model sampling, hidden provider caches, unrecorded system state, timestamps, or side effects. Conversely, `prefix` and parsed-JSON equality may intentionally accept outputs that are not byte-identical. They can be useful policies, but they do not prove identical target inputs. The runtime therefore describes rollback as recomputing from the real output and makes no unconditional "zero degradation" claim.

## 5. Expected latency

For a hit probability `p`, a simplified expected latency is

\[
\mathbb{E}[T_{STE}] = T_c + p\,\mathbb{E}[\max(T_e,T_s+T_{r,hat})+T_v\mid hit]
+ (1-p)\,\mathbb{E}[\max(T_e,T_s+T_{r,hat})+T_v+T_r\mid miss].
\]

The conditional expectations matter: hit rate may correlate with tool latency, output size, or model difficulty. A mean-only equation can hide tail regressions. Report hit/miss counts, percentiles, costs, and task quality alongside wall time.

## 6. Scope boundary

The bundled `SpeculativeMemory` deep-copies Python history and tracks commit/rollback state. It is **not** a model KV-cache implementation. A real cache integration must define provider-specific branch isolation, snapshots, cancellation, restoration, and synchronization, and test those semantics independently. External tool side effects cannot generally be rolled back; only speculate across tools safe to execute once.
