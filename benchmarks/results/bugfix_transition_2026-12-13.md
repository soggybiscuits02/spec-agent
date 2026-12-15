# Bug-Fix Transition: Local HTTP/SSE Mechanism Demo

- Baseline prefetches / speculative hits: `0` / `0`
- Baseline full passing tool output forwarded after replay miss: `True`
- Opt-in failure → synthesized/observed pass: `1 failed, 4 passed` → `5 passed` / `5 passed`
- Opt-in candidate prefetches / verified summary matches: `2` / `1`
- Opt-in speculative hits / warning misses: `1` / `1`
- Turn 3 history rewrite observed: `True`
- Warning-bearing pass refused and forwarded: `True`
- Client clean-result request wall time: `0.002056s` (not TTFT)
- Full failure/pass output equality: `False`
- Live-model/provider TTFT: **not measured**

Single local mechanism trace only; not a hit-rate, quality, or performance claim.
