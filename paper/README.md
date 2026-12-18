# Paper draft

`main.tex` is a working research draft for the runtime and ASV formulation. It distinguishes policy-input equivalence from task-quality correctness and now records one small live OpenRouter trace as descriptive, unpaired evidence only; it does not claim representative live-model speedup, task-quality improvement, KV-cache rollback, venue acceptance, or literature priority.

Compile locally with a LaTeX installation:

```bash
cd paper
pdflatex main.tex
```

Theorems that distinguish continuation STE from speculative decoding and from SWAN/SPORK call-prefetch, including JSON/prefix lossiness, are in [`docs/THEORY.md`](../docs/THEORY.md). Cite Song et al. 2026 (arXiv:2612.00940) before claiming literature position.

Before circulation or submission, expand the live-model evaluation into a paired and representative study, include task-quality measurements and complete token/cost accounting, and review the ASV abstraction assumptions for each task. The existing one-run OpenRouter report is explicitly preliminary.
