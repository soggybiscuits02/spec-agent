# Real Tool Benchmark Report

- Measured at: `2026-12-13T05:55:10.926402+00:00`
- Repository root: `.`
- Source revision: `994cccc3dac7fd966835f54818f3ccb179e1be84` (dirty working tree: True)
- Platform: `Linux-6.1.158+-x86_64-with-glibc2.36`; Python `3.11.2`
- Repetitions: 10 per command and mode
- Execution: actual subprocess calls; test run disables bytecode and pytest cache writes; no artificial delays
- Scope: tool-only; target-model latency is not included

This is a low-repetition trace from one environment with no confidence intervals; small median differences may be process noise, not a causal speedup. The predictor is an exact-output cache primed by a prior real execution, not a learned model. The overlap mode excludes target-model continuation, so these figures are not end-to-end STE or SWE-bench results.

| Tool | Sequential median (ms) | Tool + cache median (ms) | Exact matches | Semantic matches |
|---|---:|---:|---:|---:|
| `git_status` | 2.297 | 2.366 | 10/10 | 10/10 |
| `git_head` | 1.617 | 1.667 | 10/10 | 10/10 |
| `source_files` | 1.635 | 1.696 | 10/10 | 10/10 |
| `pytest_suite` | 249.085 | 249.211 | 5/10 | 10/10 |

Raw samples and output hashes are in the paired JSON file.
