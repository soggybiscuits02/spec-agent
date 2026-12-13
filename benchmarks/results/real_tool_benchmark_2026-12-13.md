# Real Tool Benchmark Report

- Measured at: `2026-12-13T05:25:49.168621+00:00`
- Repository root: `.`
- Source revision: `87d764d45b94b5a7d2ad6d531dfcf11ca3feb11f` (dirty working tree: True)
- Platform: `Linux-6.1.158+-x86_64-with-glibc2.36`; Python `3.11.2`
- Repetitions: 10 per command and mode
- Execution: actual read-only subprocess calls; no artificial delays
- Scope: tool-only; target-model latency is not included

This report records observed measurements in one environment. The predictor is an exact-output cache primed by a prior real execution, not a learned model. Do not interpret these figures as end-to-end STE or SWE-bench results.

| Tool | Real sequential median (ms) | Real tool + cache median (ms) | Exact matches |
|---|---:|---:|---:|
| `git_status` | 2.164 | 2.192 | 10/10 |
| `git_head` | 1.863 | 1.809 | 10/10 |
| `source_files` | 1.631 | 1.744 | 10/10 |

Raw samples and output hashes are in the paired JSON file.
