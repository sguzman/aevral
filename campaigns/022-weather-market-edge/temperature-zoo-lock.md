# C022 temperature-only zoo, frozen initial recipes

Implemented after complete 28-day historical RTMA acquisition, before examining model scores. The source corpus/partitions are frozen in [rtma-history-lock.md](rtma-history-lock.md). [Acquisition CI 46213164549](https://github.com/sguzman/aevral/actions/runs/46213164549) passed all four shards and union verification: 672 distinct NOAA hourly fields, 3,360 city-hour rows.

## Model recipes
One local fit per city. At target minus 30 minutes, find latest available prior analysis and require 72 consecutive hourly temperature fields, all published by cutoff; require target minus 24h observation too. Use raw temperatures in F for features and official rounded F targets. All recipes use identical eligibility. Predict residual relative to latest available temperature. Ridge/MLP features: last n temperatures centered on latest, divided by 10, latest/100, target CT hour sine/cosine with explicit 2026 DST boundary, actual gap in hours, intercept. Ridge penalty 5 except intercept. No data-dependent scaling or hyperparameter optimization. Training rows whose labels are not available by first calibration cutoff excluded; calibration labels similarly gated before test. Calibration empirical residuals pooled over hours *within city/model*, not across cities. Draws are rounded to whole F; point is draw mean, score CRPS and central 80% interval coverage. No tune on assessment.

| Recipe | Definition |
|---|---|
| persistence | latest available raw temperature |
| daily | same UTC hour previous day |
| trend3/trend6 | linear extrapolation from latest 3/6 values |
| ridge8/ridge24/ridge72 | regularized residual regression |
| mlp24 | actual existing aevral::Mlp, 29 inputs, hidden16, single residual output, seed42, 40 chronological epochs, SGD .005 |
| dense72 | existing aevral::dense::Dense, 77-24-12-1, seed42, 40 epochs, Adam .001 |

These are **adapted** one-target versions using existing Rust neural primitives, not the original airport P13 artifact or full zoo. Other architectures need compatible input/target adapters. Frozen test dates Nov10–15 UTC. Secondary evaluation: Nov23–26 CT existing exposed same-regime payout-verified market marks; physical model fit and calibration end before the market cohort, use actual official publication times and contiguous history (not assumed NOAA proxy availability), no retraining or selection from these market scores. Compare nine standalone models, 27 predeclared 10/25/50% linear pools, market-only. Event means, no executable positions. Differences in source availability between the older NOAA physical cohort and official exchange cohort documented. This is historical exploration not independent proof of an edge.

[Implementation](../../src/bin/c022_temperature_zoo.rs), commit a15b6b89e698d754311d40dd990f189642749bbf; [aggregation](score-temperature-zoo.py), commit c60137c9cf3548274280183bb318ebca555e3438; [CI workflow](../../.github/workflows/c022-temperature-zoo.yml), commit 74e576f2ad51c8eb4179b630cbcd14d62891d06e; [first run 46213521310](https://github.com/sguzman/aevral/actions/runs/46213521310). Queued at launch, do not claim scores before verified. Results expected under results/C022/temperature-zoo. No real money/orders or recurring jobs. Next inspect CI, validate cohort and scores; investigate other model families and richer exact-grid covariates without changing these frozen results.
