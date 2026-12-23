# Runtime Invariants: Short Proofs

These arguments concern the Python runtime's one-step control flow. They do not prove world-model accuracy, provider cache semantics, or equivalence for nondeterministic inference. See [Formal Model](FORMAL_MODEL.md) for the complete timing model and conditional continuation-equivalence proposition.

## Notation

A history is a finite list `H` of message dictionaries. `deepcopy(H)` denotes a recursive copy. `Call(c)` is the tool-call value selected by the target. Let `append_tool(H,c,o)` be the engine's `_with_tool_result` function, which appends an assistant tool-call record and the corresponding tool result to a fresh deep-copied history.

## Lemma 1 — Snapshot isolation

**Claim.** If a transaction is begun from history `H`, subsequent in-place mutation of `H` does not mutate the transaction's stored snapshot.

**Proof.** `SpeculativeMemory.begin` constructs `HistoryTransaction(..., snapshot=deepcopy(history))`. By the recursive-copy semantics of `deepcopy` for the supported Python values, the returned list and nested containers are distinct objects from those in `H`. Therefore mutations of the original history do not alias the snapshot. The lemma assumes the history contains values with ordinary deepcopy behavior; callers should not put live sockets, generators, or custom objects with surprising copy semantics in message content. ∎

## Lemma 2 — Transaction resolution is one-shot

**Claim.** A transaction can successfully transition from `OPEN` to `COMMITTED` or `ROLLED_BACK` at most once through `SpeculativeMemory`.

**Proof.** Both `commit` and `rollback` call `_ensure_open` before changing state. That guard raises unless the state is `OPEN`. A successful call sets a terminal state (`COMMITTED` or `ROLLED_BACK`), neither of which is `OPEN`. Every later resolution attempt therefore raises before mutating state. ∎

## Lemma 3 — Mismatch fallback uses the real output

**Claim.** If speculative execution completes with a failed verifier decision, the continuation request is constructed from the saved history branch and the actual tool output, not the predicted output.

**Proof.** In `execute_step_speculative`, the false-verification branch calls `memory.rollback(transaction)`, obtaining a copy of the transaction snapshot. It then constructs `corrected = _with_tool_result(rollback, call, real_output)` and invokes the target on a deep copy of `corrected`. The predicted continuation is not appended to `corrected`. Thus the corrective target input contains the real output. ∎

## Lemma 4 — The runtime launches one real tool operation per step

**Claim.** A normal invocation of `execute_step_speculative` launches one `tool_executor(call)` task and does not call the executor again during mismatch correction.

**Proof.** The speculative branch contains one creation site for `real_task = create_task(timed_tool())`; `timed_tool` contains the single executor call. All subsequent branches use `real_output` as data; the mismatch branch invokes only `target_llm`. No branch invokes `tool_executor` a second time. This proves a property of the runtime control flow, not that the underlying command itself cannot spawn subprocesses or have side effects. ∎

## Lemma 5 — Byte-exact verification is sound for string identity

**Claim.** Under mode `exact`, if the verifier returns `True`, the predicted and real output strings are identical.

**Proof.** The exact-mode predicate is the Python string equality expression `spec_out == real_out`. For strings this is equality of their Unicode code-point sequences. Hence the values supplied to the verifier are identical. This says nothing about equality of model hidden state or provider serialization beyond those string values. ∎

## Lemma 6 — Point-estimate adaptive routing matches its break-even equation

**Claim.** Given fixed estimates in `AdaptiveSpeculationGate.evaluate`, the returned expected saving is positive exactly when the point-estimate expected STE cost is lower than the point-estimate sequential cost, subject to the gate's additional hit-rate and known-fast policy checks.

**Proof.** The gate defines `A=max(E,S+R)`, `hit=A+O`, `miss=hit+B`, and `seq=E+R`, where `E` is estimated tool time, `S` predictor time, `R` continuation time, `O` scheduling plus verifier overhead, and `B` miss correction time. Its acceptance estimate is `p`. It computes

\[
seq - [p\,hit+(1-p)\,miss]
= E+R-A-O-(1-p)B.
\]

This value is strictly positive iff `E+R-A > O+(1-p)B`, the break-even inequality in `FORMAL_MODEL.md`. The router also applies policy guards (minimum hit rate and cold-start fast-tool bypass), so a positive point estimate is necessary but may not be sufficient for routing to STE. The proof does not turn noisy sample means into a statistical performance guarantee. ∎

## Lemma 7 — ASV canonicalizes equal abstract observations

**Claim.** In `abstract` mode, if two raw outputs map to equal `AbstractToolState` values, the speculative and sequential continuations receive identical serialized tool observations.

**Proof.** The engine invokes the configured extractor on each raw output and serializes the resulting state with `AbstractToolState.to_observation()`. The serializer sorts object keys and uses a deterministic compact JSON representation. Equal state fields therefore serialize to identical strings. Both engine paths append that serialized observation to the same prior history and tool-call record before invoking the target. ∎

## Lemma 8 — Built-in pytest canonicalization is identity on failures

**Claim.** For a parsed subprocess envelope with nonzero exit code, `canonicalize_pytest_output` returns the original output string byte-for-byte.

**Proof.** The function parses the envelope and tests `exit_code != 0` before locating or rewriting a summary line. On that branch it returns the original `output` object directly. If the envelope is malformed, it also returns the input unchanged. Therefore the built-in transform does not strip or rewrite failure output. The live ASV extractor places nonzero-exit output in its raw-output payload. This is an implementation property of the bundled pytest transform; arbitrary caller-supplied extractors have no such guarantee. ∎

## Lemma 9 — Cantelli lower bound for cumulative Dirichlet mass

**Claim.** Let the cumulative probability of the selected mutually exclusive outcomes be a random variable `P` under the supplied Dirichlet posterior, with mean `μ` and variance `σ²`. For `δ∈(0,1)`, define

\[
L=\max\left(0,\mu-\sigma\sqrt{\frac{1-\delta}{\delta}}\right).
\]

Then `Pr(P ≥ L) ≥ 1−δ` under that posterior, and `L∈[0,1]`.

**Proof.** Cantelli's one-sided inequality states that for any `a>0`, `Pr(P−μ≤−a)≤σ²/(σ²+a²)`. Set `a=σ√((1−δ)/δ)` when `σ>0`; substitution gives the upper bound `δ`, hence `Pr(P≥μ−a)≥1−δ`. Since `P` is a probability, `P≥0`; replacing a negative `μ−a` by zero cannot reduce the event probability. Also `L≤μ≤1` and `L≥0`, so `L∈[0,1]`. If `σ=0`, `P=μ` almost surely and the result holds directly. For Dirichlet categories aggregated into the selected set, `μ=P_K` and `σ²=P_K(1−P_K)/(α_0+1)`. This is a posterior probability statement conditional on the assumed Dirichlet distribution; it is not a frequentist coverage or empirical calibration guarantee. ∎

## Corollary — Conditional accepted continuation identity

Suppose the exact-mode verifier accepts, or ASV extracts equal states; the target is deterministic and stateless with respect to hidden state; and both candidate and sequential calls receive the same complete history and model configuration. Under exact mode, Lemma 5 gives identical tool strings. Under ASV, Lemma 7 gives identical canonical observations. The target therefore receives identical prompts and defines the same next-token distribution; a deterministic decoder returns the same continuation. This is input/distribution invariance, not proof that the abstraction preserved all task-relevant information or task reward.

## Lemma 10 — Episode reservations bound adapter-enforced speculative completion work

**Claim.** Suppose every speculative continuation request is sent through an adapter that enforces a positive completion-token cap `M`, and the engine successfully reserves `b` branches before launching them. The controller increments its token reservation by `bM` and never refunds it. Across an episode with configured token budget `T`, the total number of completion tokens requested by reserved speculative continuation branches is therefore at most `T` (and the cumulative number of actually aborted branches is at most the configured `max_aborted_branches`, when present; in-flight candidates temporarily consume capacity while verified winners release it).

**Proof.** Before admission, `admissible_branch_count` limits the branch count to `floor((T−R)/M)`, where `R` is the current reservation. `reserve` atomically rechecks admission, then adds exactly `bM` and rejects any total greater than `T`. Reservations are monotone and are cleared only by the explicit operator `reset`, which starts a new episode. Thus the sum of all successfully reserved `bM` values is at most `T`. If the adapter obeys its per-request output cap, each generated branch consumes no more than its reserved `M`, so cumulative requested branch-completion work is at most `T`. This is conservative because it reserves all candidate branches even if one is verified and accepted. ∎

The bound is about target-adapter completion-token limits and requests launched by this runtime. It does **not** establish remote provider billing, prompt-token, tool-call-token, or post-cancellation GPU-work bounds. The miss wall-clock metric is an observed operational threshold (step elapsed time less measured real-tool latency, floored at zero); crossing it latches future adaptive routing to sequential mode but cannot cap an already-running step. The aborted-branch budget counts actual discarded candidates rather than successful hits; in-flight reservations prevent concurrent over-admission and are released when branches settle. It does not bound remote work after cancellation.

## Lemma 11 — Non-exact hit paths may commit a different string than sequential

**Claim.** In `json`, `prefix`, and `semantic` modes, a true verifier decision does not imply that the committed hit observation equals the sequential observation string. The engine appends `candidate.normalized_observation` on a hit.

**Proof.** `VerificationGate.verify` in JSON mode compares parsed values; two strings can parse equal and differ as Python strings. Prefix mode compares `real.startswith(spec)` and is true for any nonempty prefix. Semantic mode is an arbitrary callback. The hit commit in `_continue_speculative` uses the candidate’s normalized prediction, not `real_output`. Therefore the sequential and hit transcripts can diverge on the tool string even though the verifier returned true. Exact mode is excluded by Lemma 5. Abstract mode is excluded when `to_observation()` is deterministic and states are equal (Lemma 7). See Theorem 2 in [THEORY.md](THEORY.md). ∎

## Non-claims

- Prefix, JSON, and callback-based semantic verification do not establish byte-identical target contexts. ASV does so by canonicalization when extracted states compare equal, but does not establish that the abstraction is sufficient for task quality.
- Python history rollback does not restore a remote or local model's KV cache.
- No control-flow invariant can undo an external side effect from the one real tool call.
- These proofs establish behavior of the implementation, not a statistical speedup or accuracy bound for a predictor.
