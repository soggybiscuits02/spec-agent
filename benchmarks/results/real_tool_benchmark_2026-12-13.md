# Real Tool Benchmark Report

- Measured at: `2026-12-14T15:20:03.689652+00:00`
- Repository root: `.`
- Source revision: `2a79e721124647b9c3989e94633ec417dbc0f5cf` (dirty working tree: False)
- Platform: `Linux-6.1.158+-x86_64-with-glibc2.36`; Python `3.11.2`
- Repetitions: 10 per command and mode
- Execution: actual subprocess calls; test run disables bytecode and pytest cache writes; no artificial delays
- Scope: tool-only; target-model latency is not included

This is a low-repetition trace from one environment with no confidence intervals; small median differences may be process noise, not a causal speedup. The predictor is an exact-output cache primed by a prior real execution, not a learned model. Canonical exact matches apply only the documented pass-summary duration projection; outcome-only matches are a coarse diagnostic that is not used for acceptance. The overlap mode excludes target-model continuation, so these figures are not end-to-end STE or SWE-bench results.

| Tool | Sequential median (ms) | Tool + cache median (ms) | Raw exact | Canonical exact | Outcome-only |
|---|---:|---:|---:|---:|---:|
| `git_status` | 2.521 | 2.393 | 10/10 | 10/10 | 10/10 |
| `git_head` | 1.850 | 1.842 | 10/10 | 10/10 | 10/10 |
| `source_files` | 2.029 | 1.845 | 10/10 | 10/10 | 10/10 |
| `pytest_suite` | 6389.885 | 6393.796 | 0/10 | 10/10 | 10/10 |

Raw samples and output hashes are in the paired JSON file.
