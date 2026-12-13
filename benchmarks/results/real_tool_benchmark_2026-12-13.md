# Real Tool Benchmark Report

- Measured at: `2026-12-13T06:02:02.113874+00:00`
- Repository root: `.`
- Source revision: `676277c445cf6b9c005f0ce53b4703bdb33a8468` (dirty working tree: True)
- Platform: `Linux-6.1.158+-x86_64-with-glibc2.36`; Python `3.11.2`
- Repetitions: 10 per command and mode
- Execution: actual subprocess calls; test run disables bytecode and pytest cache writes; no artificial delays
- Scope: tool-only; target-model latency is not included

This is a low-repetition trace from one environment with no confidence intervals; small median differences may be process noise, not a causal speedup. The predictor is an exact-output cache primed by a prior real execution, not a learned model. Canonical exact matches apply only the documented pass-summary duration projection; outcome-only matches are a coarse diagnostic that is not used for acceptance. The overlap mode excludes target-model continuation, so these figures are not end-to-end STE or SWE-bench results.

| Tool | Sequential median (ms) | Tool + cache median (ms) | Raw exact | Canonical exact | Outcome-only |
|---|---:|---:|---:|---:|---:|
| `git_status` | 2.404 | 2.393 | 10/10 | 10/10 | 10/10 |
| `git_head` | 1.875 | 1.880 | 10/10 | 10/10 | 10/10 |
| `source_files` | 1.890 | 1.968 | 10/10 | 10/10 | 10/10 |
| `pytest_suite` | 246.851 | 247.672 | 6/10 | 10/10 | 10/10 |

Raw samples and output hashes are in the paired JSON file.
