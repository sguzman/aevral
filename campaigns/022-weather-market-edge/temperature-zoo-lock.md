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

## V1 verified results (2026-11-28 CT)

[Run 46213521310](https://github.com/sguzman/aevral/actions/runs/46213521310) succeeded (Rust adapter tests, build, fit, scoring and evidence persistence). [Results](../../results/C022/temperature-zoo/). All five cities: 334 train, 119 calibration, 144 assessment targets; 6,480 physical predictions and 997 historical market contracts across 336 city-hour-date events, all common across nine variants. No executable positions.

| City | Best physical model | MAE F | CRPS F | Market Brier | Best blended Brier | Blend |
|---|---|---:|---:|---:|---:|---|
| NYC | ridge72 | .99404762 | .69497211 | .09319281 | .09250908 | trend6 10% |
| Las Vegas | ridge72 | 1.25420168 | .87374361 | .13402219 | .12367709 | daily 50% |
| SF | ridge24 | 1.38783847 | 1.01435182 | .13558803 | .13549988 | ridge72 10% |
| LA | ridge72 | 1.39781746 | .98648528 | .12388607 | .12600931 | daily 10% |
| Miami | ridge24 | 1.40505369 | .99348416 | .13802166 | .13800024 | trend3 10% |

All physical winners ridge; SF no longer lowest MAE on this distinct six-day historical cohort with conservative NOAA availability. The 50% Las Vegas previous-day blend reduces Brier 7.72%, log loss .40641413 vs market .43931268 (206 contracts, 65 events, only four dates). Post-hoc subgroup/weight selection; exploratory only. Overall market .12463945/.40973495 beats all V1 alternatives; best alternative daily 10% .12591123/.41334382. No profit or fill evidence.

## V2 expanded temporal architecture screen

After viewing V1, freeze six additional recipes for the **exposed** physical and market cohorts; this is no longer an untouched holdout. Reuse original Rust recurrent (RNN/GRU/LSTM), temporal (CNN/TCN), attention implementations, with a new 80-feature temperature-only schema: 72 values relative to latest divided by 10, latest/100, origin CT sine/cosine (explicit DST), weekly UTC sine/cosine, 24h/6h/1h origin-relative temperature differences divided by 10. No invented weather covariates. Actual 24-hour label vectors, normalized residuals relative to latest, only where all labels published before first calibration cutoff. Deduplicate origins. Six models seed42, 20 chronological epochs, Adam .001; recurrent and conv patch 6, original C009 constructors; attention original constructor. Infer the appropriate output index based on actual target-origin gap. Retain nine V1 recipes unchanged, same common physical/market evaluation and city-specific calibration. V2 15 standalone, 45 fixed pools, market-only; new directory. [Source](../../src/bin/c022_temperature_zoo_v2.rs) commit 4d87ef38b6effcc27af7fe9cc50a4cced0c6e9a4; [scorer](score-temperature-zoo-v2.py) commit 03a1c0aa446aa495cdba453507a3e7e727eea12a; [workflow](../../.github/workflows/c022-temperature-zoo-v2.yml) commit db8e56e02cc1cee02288efcab623264f7756ef98; [run 46214327673](https://github.com/sguzman/aevral/actions/runs/46214327673) queued at launch. Inspect results, verify V1 parity, assess robustness by date blocks. P13 and other covariate-dependent recipes still require compatible data or a properly defined adaptation. No actual trades, no scheduled chat continuation.
