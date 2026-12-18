# Architecture

```text
                         target model: tool call
                                  |
                    +-------------+-------------+
                    |                           |
             real tool executor          world-model prediction
                    |                           |
                real output             speculative target call
                    +-------------+-------------+
                                  |
                         verification gate
                         /              \
                      match            mismatch
                        |                  |
                 commit history      rollback history;
                 and continuation    recompute from real output
```

## Components

- `core.engine`: asynchronous orchestration, sequential baseline, and adaptive routing entry point.
- `core.controller`: injection point for one observation-verifier implementation shared by an in-process engine and HTTP proxy. Both invoke it for candidate-vs-observation matching when given the same controller. The adapters still own distinct protocols, canonicalization inputs, tool execution, and commit rules; the proxy retains independent request-envelope/prefix/call-ID guards and cannot relax them through a custom verifier.
- `core.gate`: online per-tool expected-cost gate with sequential fast path and latency/hit-rate telemetry.
- `core.verifier`: byte-exact, parsed-JSON, prefix, callback-semantic, and Abstract State Verification (ASV). ASV canonicalizes both branches' target observations; it does not validate abstraction sufficiency.
- `core.memory`: isolated history snapshots with one-shot transaction state. Provider KV-cache state is not included.
- `models.local_vllm`: async OpenAI-compatible target and world-model adapters. These depend on the optional OpenAI SDK, support compatible local vLLM endpoints, and retain optional provider token/cache counters when returned. Counters are telemetry, not cache correctness proofs.
- `tools.subprocess`: guarded subprocess execution. Only named, application-registered command builders can execute; there is no shell interpolation.
- `tools.canonicalize`: opt-in pytest summary-duration projection. It is identity for nonzero exit codes and preserves the full failure output.
- `tools.output_cache`: exact replay world model useful for a warm-cache upper-bound measurement. It is not a learned predictor.

## Data flow and failures

The target first returns `{"tool": name, "args": object}`. The engine starts the actual tool and world model concurrently. Once the prediction arrives, the target computes a candidate continuation. The verifier compares prediction and actual output. A hit commits the candidate transcript. A miss discards it and calls the target again with actual output. A world-model error takes the same fallback path; real tool errors propagate.

Only one environment call is made. The continuation may be computed twice on a miss, so misses consume additional inference resources and may increase tail latency. Inference calls are not assumed to share a transactional provider cache.

## Trust and safety

World-model output is untrusted until verified. Verifier policy is correctness-critical. Subprocess builders are trusted code and should use fixed argv vectors, validate arguments, set a repository-scoped working directory, and avoid mutation. The default benchmark tools are read-only. A general-purpose agent should use explicit authorization, timeouts, output limits, network controls, and audit logs before exposing tools to a model.
