# C051 final — realized covariance and dependence

Closed 2026-12-12 local / 2026-12-13 UTC. M01 run49033815000 passed independent numerical replay of 41072 feature origins, 161264 target matrices, 349370 forecast matrices, 8 ridge fits and 1048110 forecast entries. M02 initial run49035808043 passed all source and numerical gates and primary scoring but failed before independent bootstrap due to B draw-count shadowing by ETH variance; technical fix ede39987ad745d47f7b0c666e9af8e297e437184 changed only variable naming. Corrected run49042845608 succeeded; evidence b85f0baedd6d3ee76bc699f533e8dfbedbe72bc1, ../../results/C051/m02/. Both score gates PASS 40 24 36 108 30000 zero assessment. All six M01 fingerprints reproduced; maximum mean matrix loss replay error 3.552713678800501e-15, adjusted upper endpoint discrepancy 5.773159728050814e-15, critical value discrepancy 2.7533531010703882e-14. Exact sign counts and classifications agree. All 30000 joint draws valid.

36 comparisons vs static_corr_strong: 3 robust, 18 suggestive, 15 no observed improvement. Best observed candidate by horizon:

| Hours | Candidate | Mean matrix loss delta | Classification | Development reference |
|---:|---|---:|---|---|
|1|shrink_corr_strong|-0.1037546057|robust|shrink_corr_strong|
|6|ridge_lag_corr_strong|-0.1035376485|suggestive|static_corr_strong retained|
|24|ridge_corr_strong|-0.0911850779|robust|ridge_corr_strong|
|168|persistence_corr_strong|-0.0711435088|suggestive, exploratory|static_corr_strong retained|

All three robust contrasts share exact fixed marginal RV forecasts. 24h ridge_lag_corr_strong also robust (-0.0911098730). Primary 336h-block simultaneous intervals: 1h shrink [-0.18282107,-0.02468814]; 24h ridge [-0.16421907,-0.01815109]; 24h ridge_lag [-0.16446836,-0.01775138]. All three block-length adjusted upper bounds negative. Two of four horizons promote development-only candidates. These are absolute differences in proper matrix loss, not relative percentage improvements or financial returns.

Same-marginal attribution: shrinkage combines long-run and causal multiscale dependence, ridge uses trailing correlation and calendar predictors. Dynamic dependence contributes independently of changing marginal RV forecasts in the controlled comparison. Lag-augmented ridge minus ordinary ridge descriptive deltas at 1/6/24/168h: +0.00006919, -0.00052790, +0.00007520, +0.00071145. No evidence of incremental lead-lag usefulness from these tiny untested differences, no causal spillover claim. Static covariance and unregularized-in-shape persistence covariance (with common diagonal epsilon) never improve the strong reference; multiscale covariance and fixed hedge-factor only suggestive at 1h, worse at all other horizons. No robust seven-day result. Correlation MAE descriptively improves from .10636 to .09762 at 1h shrinkage and .05872 to .04547 at 24h ridge; these are secondary diagnostics, not separate tests. No observed zero-denominator correlation exclusions. All negative results preserved.

2024 repeatedly reused development, fixed two ex-post sentinel pairs; no independent assessment/prospective confirmation, directional or economic edge conclusions, commercial/Kairon reuse or trading. Linux runtime receipts do not establish locked-Nix parity. C051 closed; C052 directional and relative returns design next, under existing program. No additional model rescue or new acquisition authorized by closure.
