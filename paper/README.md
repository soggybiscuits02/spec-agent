# Paper draft

`main.tex` is a working research draft for the runtime and ASV formulation. It deliberately labels the current subprocess results as tool-only, distinguishes policy-input equivalence from task-quality correctness, and does not claim a live-model speedup, KV-cache rollback, venue acceptance, or literature priority.

Compile locally with a LaTeX installation:

```bash
cd paper
pdflatex main.tex
```

Before circulation or submission, add a verified related-work bibliography, update the benchmark results from a live-model evaluation, include task-quality measurements and raw-trace details, and review the ASV abstraction assumptions for each task.
