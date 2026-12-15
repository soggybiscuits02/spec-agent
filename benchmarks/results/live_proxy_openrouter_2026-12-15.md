# Live OpenRouter Proxy Benchmark Report

- Measured at: 2026-12-15T17:26:13.212268+00:00
- Source revision: bb3558a36ea6dcf8df6f6ddeb27d461886755e8c (working tree dirty at report generation: False)
- Platform: Windows-11-10.0.26300-SP0; Python 3.12.10
- Provider / model: OpenRouter / upstage/solar-mini-4-5
- Protocol / mode / steps: openai / both / 8
- Proxy counters: hits 4, misses 1, aborts 1
- Calibration samples: 7; empirical selected hit rate: 0.8

## Harness disclosures

A temporary out-of-tree harness was used:

- The benchmark prompt was overridden to request the allowlisted command pytest -q on every tool turn.
- In the harness only, the command key `pytest -q` was mapped to `tests/test_proxy_speculation.py` so each real pytest subprocess was deterministic and slow enough to overlap upstream TTFT.
- On the final tool call of each mode, a temporary failing test was added to that pytest invocation and removed immediately afterward; it is not in the repository.

The measurements use real OpenRouter calls, the real proxy/passthrough HTTP/SSE paths, and real pytest subprocesses. This is one small descriptive trace, not a representative speedup claim.

## Results

| Mode | Next-turn TTFT samples (ms) | Mean (ms) | Upper-middle median (ms) |
|---|---|---:|---:|
| Passthrough (n=8) | 682.02, 1531.17, 844.96, 626.66, 598.43, 457.30, 431.19, 1853.95 | 878.21 | 682.02 |
| Speculative (n=8) | 561.87, 414.07, 710.01, 2.30, 2.33, 2.32, 2.58, 556.52 | 281.50 | 414.07 |
| Speculative verified hits (n=4) | 2.30, 2.33, 2.32, 2.58 | 2.38 | 2.33 |
| Speculative miss (n=1) | 556.52 | 556.52 | 556.52 |

| Proof metric | Value | Basis |
|---|---:|---|
| hit_ttft_ms | 2.38 ms | Verified-hit next-turn mean |
| step_speedup_p50 | 1.65x | Passthrough median / speculative median |
| step_speedup_mean | 3.12x | Passthrough mean / speculative mean |
| hit_only_step_speedup | 368.92x | Passthrough mean / verified-hit mean |
| miss_tax_pct | -36.63% | One miss sample vs passthrough mean; unpaired |
| `token_overhead_ratio` | `null` | Losing/cancelled branch provider usage is not instrumented |

Raw benchmark output and proxy diagnostics are in the paired JSON file. Ratios are unpaired descriptive observations from a single run; the one miss sample, small trial count, and harness modifications do not establish a representative end-to-end speedup. The prior exploratory run's 2.29x figure excluded its maximum outlier post hoc and is not the p50 ratio; this report records the runner's p50 and mean ratios directly from raw samples.
