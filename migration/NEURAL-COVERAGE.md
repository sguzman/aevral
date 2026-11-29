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
| neural.rs | lisp/training-order, registry | all 42 labels, deterministic train protocol and dispatch verified; registry suite 2562 values including legacy |
| neural/strategy.rs | lisp/strategy, training-order | all 28 recipe wrappers and staged fit; 2828 exact; CI 46297263547 |
| neural/optimization.rs | lisp/dense-batch, structured, training-order | optimizer primitives verified; all 18 C012 configs, schedule, suffix, early stop, accounting and checkpoint trainer implemented; 1260 comparisons verified; C015 wrapper/deploy later |
| src/architecture.rs | lisp/registry | all six legacy labels, SGD/Adam dispatch verified in registry suite |

C009 registry has 42 labels (31 explicit plus 11 structured). Primitive coverage is not full registry parity. Need exact label/seed/dimension/prediction/step registry test. C010 wrappers and C012 training must be verified on synthetic chronological fixtures; annual fold orchestration, runtime guards, scoring and deployment integration later M04/M06/M07. Do not close M03 until the model-level strategy/config/dispatch paths are verified. Preserve original source and evidence.

M03 model-level gate accepted: [CI 46314958111](https://github.com/sguzman/aevral/actions/runs/46314958111) passed all suites, including C012 (max delta 1.387778780781e-16) and registry (1.110223024625e-16). Annual orchestration, runtime guard/reporting, deployment and performance remain explicitly assigned to later gates. No full migration acceptance yet.

API error boundary: Lisp rejects malformed/nonfinite data with invalid-data before mutation when checked; Rust often uses NaN/false or assertion for invalid numeric inputs. Model-level trainers must stop on errors; campaign-level conversion to blocked/error reports belongs to M06. No tolerance changes.
