# C023 physical-only baseline experiment — 2026-12-01

Acquisition 46780661472 and Rust 46780661460 passed. 94/95 validated days, 2257 hours; Oct1 absent, Nov1 25 hours with raw repeated HE0200 *. Historical display revision unknown. No verified first-release settlement, no market access. Freeze existing corpus by hashes:
```
512c701bde69b57b07d14941b566a39862d0281499f37c2a42137376525e2c8a  sources.csv
f5c5a50ece76f3730f9325978b2f8855d1226f75a1e610905ac4f1c85807364e  hourly.csv
bd65cbd96524b5b74129a4d815665eac13e774d739440570c47ddc0a7f55b077  daily.csv
bb761fb1d1134d4c5f270783790410bbf5abe2d94ca3f13b2efc0f1e053b17d3  issues.csv
3d185d2da70ebceed2eccc1fac6678f36f4938fdc7e1e304333b4b5dab32278b  run.log

```

This is a retrospective physical-only reference experiment, not point-in-time backtest. Historical revised lag values may not have been available at forecast time. Use conservative two-day lag (still not certified publication availability), calendar-exact lags, no interpolation, no target-day actual features. Compare only shared eligible origins with day-2, day-3, day-7, day-14 available. Split target dates Aug28–Oct15 training, Oct16–Nov7 calibration, Nov8–30 holdout. Freeze before fitting; holdout results remain exposed exploratory thereafter. No retuning on holdout. Training sample small and seasonal distribution shift is material.

Frozen candidates: lag2, lag7, mean(lag2,lag3,lag7), weekday-adjusted lag2 (training weekday mean residual from lag2, shrink by n/(n+5)), linear ridge on lag2,3,7,14 and weekday sin/cos, with standardized training features/target and fixed penalty 1 or 10. For each recipe construct predictive draws by adding its calibration residuals to point forecast, no bias adjustment of point for MAE. Report MAE, RMSE, WAPE, mean error, empirical CRPS and 80% interval coverage on same holdout, calibration count. No market P&L. CPU Rust std-only. Verify dates, hashes, missing-lag exclusion and finite outputs. Later acquire longer archive and operator forecast vintages separately; independent fresh holdout needed for new recipes.

## Baseline execution checkpoint

CI 46781639880 and Rust 46781639789 passed. Frozen split 30/23/23 eligible origins. Metrics persisted in results/C023/physical-baselines. Weekday lag2 MAE 2235.764619 MW, WAPE 4.075835%, vs lag2 2492.833913 MW. Ridge10 minimum CRPS 1852.703257 MW despite MAE 5281.168289 and mean error +5241.696155; residual calibration absorbs bias, not evidence of better point predictions. Existing Nov8–30 test exposed; no further recipe selection on it. Next bounded archive schema discovery 2023–26 official ZIPs, pinned spreadsheet reader for acquisition glue only, CPU Rust models unchanged. Inspect exact native-load versus forecast-zone totals, DST and revisions; no assumption of equivalence. New chronological holdout to be locked before next tournament, exclude already exposed 2026 cohort from confirmatory claims. Market permission and first-release gates unchanged.
