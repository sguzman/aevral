# M03 neural coverage audit (2026-11-29)
Reference: frozen pre-migration source. All checks are CPU-only, synthetic or archived, never new forecasts.

| Source | Implementation | Evidence / disposition |
|---|---|---|
| src/lib.rs, dense.rs, adam.rs | lisp/dense*, adam, numeric | M02 verified; actual LAX artifact |
| src/recurrent.rs | lisp/recurrent | 3096 exact |
| src/convolution.rs | lisp/convolution | 1548 exact |
| src/attention.rs | lisp/attention | 774 exact |
| neural/residual.rs | lisp/residual | 1161 exact |
| neural/encoder.rs | lisp/patch-encoder | 1935 exact |
| neural/seq2seq.rs | lisp/seq2seq | 774 exact |
| neural/state_mixture.rs | lisp/state-mixture | 1935 exact |
| neural/structured.rs | lisp/structured | 4644 exact incl. MAE batch |
| neural/strategy/objectives.rs | lisp/objectives | 351 exact; CI 46296892176 |
| neural.rs | lisp/training-order | SplitMix/shuffle implemented; model recipe dispatch, train protocol pending |
| neural/strategy.rs | lisp/strategy, training-order | all 28 recipe wrappers and staged fit; 2828 exact; CI 46297263547 |
| neural/optimization.rs | lisp/dense-batch, structured, training-order | optimizer primitives verified; all 18 C012 configs, schedule, suffix, early stop, accounting and checkpoint trainer implemented; parity pending; C015 wrapper/deploy later |
| src/architecture.rs | existing model implementations | legacy dispatch pending |

C009 registry has 41 labels (30 explicit plus 11 structured). Primitive coverage is not full registry parity. Need exact label/seed/dimension/prediction/step registry test. C010 wrappers and C012 training must be verified on synthetic chronological fixtures; annual fold orchestration, runtime guards, scoring and deployment integration later M04/M06/M07. Do not close M03 until the model-level strategy/config/dispatch paths are verified. Preserve original source and evidence.

Next: verify C012 config/trainer and final C009/legacy registry audit.
