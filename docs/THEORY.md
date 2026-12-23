# Continuation STE: theorems, limits, and what is not a breakthrough

This note is mathematics, not a priority claim. Speculative *token* decoding is Leviathan et al. (2023). Speculative *tool-call* execution with containment (prefetch a wider call, serve a narrower one) is SWAN (Song et al., 2026, arXiv:2612.00940), with SPORK (Bai et al., 2026) as the exact-match call-prefetch baseline. This repository does a third, orthogonal thing: **continuation speculation**. The real tool still runs once, in the harness. A world model predicts the observation; the target continuation is computed from that prediction and kept only if a verifier accepts.

Call speculation extra-executes tools. Continuation speculation extra-executes models. They compose; neither dominates the other. Anyone selling “the first lossless speculative tool execution paper” after December 2026 is not reading.

Notation follows [FORMAL_MODEL.md](FORMAL_MODEL.md). \(\pi(\cdot\mid h,c,o)\) is the target continuation law. \(O=E(c,s)\) is the real observation. \(\hat O=W(c,h)\) is the prediction. \(V(\hat o,o)\) is the verifier. On a hit the engine currently commits \(\hat o\) (or its ASV serialization) together with a continuation sampled from \(\pi(\cdot\mid h,c,\hat o)\). On a miss it samples from \(\pi(\cdot\mid h,c,o)\).

---

## Theorem 1 — Exact-match continuation STE is lossless without rejection sampling

**Assumptions.** (i) \(V\) is byte-exact string equality. (ii) The real tool is invoked once with the sequential call \(c\). (iii) On \(V(\hat O,O)=\bot\), the continuation is redrawn from \(\pi(\cdot\mid h,c,O)\) and \(\hat O\) is discarded. (iv) Continuation sampling noise is independent of \((\hat O,O)\) given the prompt \((h,c,\cdot)\). (v) No other hidden state (KV, batching) distinguishes the hit prompt from the sequential prompt when the strings are equal.

**Claim.** The law of the emitted continuation \(R\) equals the sequential law \(\pi(\cdot\mid h,c,O)\).

**Proof.** Condition on \((h,c,O)\). If \(\hat O=O\), then \(R\sim\pi(\cdot\mid h,c,\hat O)=\pi(\cdot\mid h,c,O)\). If \(\hat O\neq O\), assumption (iii) draws \(R\sim\pi(\cdot\mid h,c,O)\). In both cases \(R\mid h,c,O\sim\pi(\cdot\mid h,c,O)\). Mixing over \(\hat O\) does not change that. ∎

**Why this is not Leviathan.** Speculative decoding accepts a token drawn from a *draft* law \(q\neq p\) and must apply \(\min(1,p/q)\) plus a residual resample to restore \(p\). Continuation STE never keeps a sample from a wrong prompt: equality of the observation *is* prompt identity. Residual resampling is unnecessary.

**Why this is not SWAN.** SWAN prefetches *tools* during reasoning and serves by containment on arguments. This theorem never extra-executes a tool and says nothing about argument mismatch.

---

## Theorem 2 — JSON, prefix, and semantic hits are not lossless unless a joint canonicalizer is used on both paths

**Claim.** If \(V(\hat o,o)=\top\) does not imply \(\hat o=o\) as strings, and the hit path commits \(\hat o\) while sampling \(R\sim\pi(\cdot\mid h,c,\hat o)\), then in general
\[
\mathcal{L}(R)\neq\pi(\cdot\mid h,c,o).
\]
The sequential agent saw \(o\); the speculative agent saw \(\hat o\).

**Proof.** Take JSON mode with \(\hat o=\texttt{\{"a":1,"b":2\}}\) and \(o=\texttt{\{"b":2,"a":1\}}\). Parsed equality holds, so \(V=\top\). The two prompts differ as byte strings. Any \(\pi\) that is not invariant to JSON key order (every real chat model) yields \(\pi(\cdot\mid h,c,\hat o)\neq\pi(\cdot\mid h,c,o)\). Prefix mode with \(\hat o=\varepsilon\) was a degenerate case; even after rejecting the empty string, \(\hat o\) a nonempty proper prefix of \(o\) is the same argument. Semantic comparators that return true on distinct strings are the same argument. ∎

**Repair (if you want lossless JSON).** Do not speculate in JSON/prefix/semantic mode, *or* replace both sequential and speculative observations by a deterministic canonical serializer (ASV) *before* calling \(\pi\). Then Theorem 3 applies. Committing the real string \(o\) on a JSON hit while keeping a continuation sampled from \(\hat o\) makes the transcript internally inconsistent; that is not a repair.

The engine’s hit path commits `candidate.normalized_observation`, not the sequential string, so Theorem 2 describes the current implementation for non-exact, non-ASV modes.

---

## Theorem 3 — ASV is lossless for the canonicalized policy, not for the original policy

Let \(\alpha\) be an extractor and \(\kappa\) its deterministic serializer. Write \(\pi_\alpha(\cdot\mid h,c,o):=\pi(\cdot\mid h,c,\kappa(\alpha(o)))\).

**Claim.** If both the sequential and speculative paths feed \(\kappa(\alpha(\cdot))\) to \(\pi\), and the hit condition is \(\alpha(\hat O)=\alpha(O)\), then \(R\sim\pi_\alpha(\cdot\mid h,c,O)\). This equals the original sequential law \(\pi(\cdot\mid h,c,O)\) if and only if \(\kappa\circ\alpha\) is a sufficient statistic for \(\pi\) given \((h,c)\):
\[
\alpha(o)=\alpha(o')\implies\pi(\cdot\mid h,c,o)=\pi(\cdot\mid h,c,o').
\]

**Proof.** Hit \(\Rightarrow\alpha(\hat O)=\alpha(O)\Rightarrow\kappa(\alpha(\hat O))=\kappa(\alpha(O))\), so both paths share a prompt and Theorem 1 applies to \(\pi_\alpha\). If \(\kappa\circ\alpha\) is not sufficient, there exist \(o,o'\) with \(\alpha(o)=\alpha(o')\) but \(\pi(\cdot\mid h,c,o)\neq\pi(\cdot\mid h,c,o')\). ASV then implements \(\pi_\alpha\), a different agent. ∎

Pytest duration-stripping is sufficient iff \(\pi\) does not condition on the duration token. That is an empirical claim about a model, not a theorem about \(\alpha\).

---

## Theorem 4 — Tight expected wall-clock saving under the stage model

Assume \(T_{\hat r}=T_r\), overhead \(T_\mathrm{ov}:=T_v+T_\mathrm{oh}\ge 0\), and hit probability \(p=\Pr[V(\hat O,O)=\top]\). Let \(A=\max(T_e,T_s+T_r)\) and \(D=\max(T_e,T_s)\). Let \(C\) be cancellation delay only on the in-flight miss event \(T_s\le T_e<T_s+T_r\).

**Claim.**
\[
\mathbb{E}[T_\mathrm{seq}-T_\mathrm{STE}]
= p\bigl(T_e+T_r-A-T_\mathrm{ov}\bigr)
-(1-p)\bigl(D-T_e+C+T_\mathrm{ov}\bigr).
\]
In particular the saving is at most \(p\,T_r-T_\mathrm{ov}\), with equality on hits iff the continuation is fully hidden (\(T_s+T_r\le T_e\)) and misses are impossible or costless.

**Proof.** \(T_\mathrm{seq}=T_c+T_e+T_r\), \(T_\mathrm{hit}=T_c+A+T_\mathrm{ov}\), \(T_\mathrm{miss}=T_c+D+C+T_\mathrm{ov}+T_r\). Subtract and take \(\mathbb{E}\) over the hit Bernoulli. \(D-T_e=\max(0,T_s-T_e)\ge 0\), so every miss contributes a nonpositive term except for the \(-T_r\) that cancelled against sequential’s continuation—wait: \(T_\mathrm{seq}-T_\mathrm{miss}=T_e-D-C-T_\mathrm{ov}\le 0\). Misses never help wall-clock under this model. \(T_e+T_r-A=\min(T_r,\,T_e-T_s)\) when \(T_s+T_r>T_e\) wait:

- If \(T_s+T_r\le T_e\), then \(A=T_e\) and \(T_e+T_r-A=T_r\).
- If \(T_s+T_r>T_e\), then \(A=T_s+T_r\) and \(T_e+T_r-A=T_e-T_s\le T_r\).

So the hit contribution is at most \(T_r-T_\mathrm{ov}\). Multiply by \(p\) and subtract a nonnegative miss tax. ∎

**Corollary (no free lunch).** If \(p=0\), expected saving is \(\le -T_\mathrm{ov}-\mathbb{E}[D-T_e+C]\le 0\). A world model that never hits cannot be a latency optimization. Publishing a 300 ms `sleep` as speedup is Theorem 4 with \(p=1\) and a fake \(T_r\).

---

## Theorem 5 — Dichotomy: no extra tool execution \(\Rightarrow\) no containment hits

Let \(\mathcal{A}\) be the class of procedures that invoke the environment \(E(c,s)\) **exactly once per step**, with the sequential call \(c\). Let \(\mathcal{C}\) be SWAN-style procedures that may fetch a region \(c'\supseteq c\) and derive \(\mathrm{obs}(c,s)\) from \(\mathrm{obs}(c',s)\).

**Claim.** There exist tools with a nontrivial containment order (file read of a superset of bytes, SQL `SELECT *` vs a projection) such that \(\mathcal{C}\) can serve the sequential observation before \(E(c,s)\) returns, while every procedure in \(\mathcal{A}\) still waits on \(E(c,s)\) (or on a prediction of its *output*, which is a different random variable). Consequently no algorithm in \(\mathcal{A}\) can dominate SWAN on argument-mismatch hits.

**Proof.** Take a deterministic read tool. Sequential call \(c\) reads path \(p\). SWAN prefetched \(c'\) reading parent directory \(p^+\supset p\) and can derive the file bytes. The sequential observation is available from the prefetch without executing \(c\). Any \(A\in\mathcal{A}\) is forbidden from executing \(c'\neq c\), so it cannot possess those bytes unless \(W\) predicts them. \(W\) predicting file contents is not the same mechanism as having fetched them; on a cold file it fails. ∎

This is the safety/expressivity fork this repository chose: **never extra-execute tools**, therefore **never win SWAN’s containment cases**. That is a design theorem, not a defect in SWAN.

---

## Theorem 6 — Non-monotone \(K\) (exhaustive width search is necessary)

Let posterior masses on distinct observations be \(p_1\ge p_2\ge\cdots\), hit mass \(P_K=\sum_{k=1}^K p_k\), continuation cost linear in \(K\) via contention \(\kappa(K)=1+\alpha(K-1)\), \(\alpha>0\). Expected objective
\[
J(K)=P_K\,A(K)+(1-P_K)M(K)+\lambda\sum_{k=1}^K u_k
\]
with \(A(K)\) increasing in \(K\) through \(\kappa(K)\).

**Claim.** \(J(K)-J(K-1)\) can change sign more than once. The minimizer over \(\{0,\ldots,K_{\max}\}\) need not be the largest \(K\) with positive one-step gain. Therefore a monotone “add a branch while \(\Delta J<0\)” rule is not optimal for this objective.

**Proof sketch.** The discrete derivative is \(p_K(M-A)+\text{contention increment}+\lambda u_K\). A large \(p_K\) can make \(K=2\) better than \(K=1\) while a later tiny \(p_K\) plus linear contention makes \(K=4\) worse than \(K=3\) even if \(K=2\) was good. A two-point mass at \(1/2,1/2\) with huge \(u_2\) makes \(K=1\) optimal; the same masses with \(u_2=0\) and \(T_e\) large make \(K=2\) optimal. Exhaustive enumeration over a cap of 16, as the gate does, is justified; a greedy staircase is not. ∎

This is an operations-research lemma, not a concentration inequality. Cantelli on a Dirichlet posterior (Lemma 9 in [PROOFS.md](PROOFS.md)) is textbook and is **not** a contribution.

---

## What would actually be a paper

Ranked by whether a competent reviewer at OSDI / SOSP / NeurIPS would stay awake.

1. **Composition without trajectory drift.** Call speculation (SWAN) + continuation speculation (here) + token speculative decoding, with a lockstep proof that the transcript equals sequential, *including* when SD is on. SWAN reports 8% task inconsistency with speculative decoding enabled. Fixing that is the result people would cite.
2. **SWE-bench Verified, lockstep transcripts, paired latency, token accounting for cancelled branches.** SWAN already did the first three for call prefetch. Doing it for continuation STE, and reporting loser-branch tokens (this repo still has `token_overhead_ratio = null`), is the systems paper. Theorem 1 is the math appendix, not the title.
3. **A tool contract for subprocess/pytest containment** that is as tight as SWAN’s file/SQL contracts, with a derivation function that is identity on failures (this repo’s Lemma 8) and still hides pytest latency. Hard, because pytest is not a containment-ordered read.
4. **A sequentially valid gate** (always-valid inference, e2-process, or a Bayesian decision with a proper scoring rule and a budget) instead of a sliding-window Wilson vs Cantelli heuristic. The heuristic is fine as engineering; it is not a statistical contribution.

None of these is “Dirichlet + Cantelli + a 1.65× unpaired OpenRouter table.”

---

## Related work (minimal)

| Work | Speculates | Extra tools? | Lossless mechanism |
|---|---|---|---|
| Leviathan / Chen 2023 | Tokens | No | Rejection sampling restoring \(p\) |
| Medusa / EAGLE | Token trees | No | Same family |
| SPORK (Bai 2026) | Tool *calls* during think | Yes | Exact argument match |
| SWAN (Song et al. 2026) | Tool *calls*, widened | Yes | Containment + derivation |
| This repo | Tool *observations* / continuations | No | Exact (or ASV) observation match + miss redraw |

Cite SWAN in the paper draft. An abstract that still says this is an isolated “STE” invention is out of date as of 1 Dec 2026.
