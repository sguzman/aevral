# C021 — ERCOT hourly electricity demand: final report

**Closed 2026-11-28. Positive baseline-relative result, negative operator-relative result.** Residual ridge L02 was the validation winner and remained first on the retrospective test. No further grid expansion, feature optimization or training is authorized under this pilot.

## Data and protocol

The pinned EIA-930 ERCO source is [Zenodo 18366739](https://doi.org/10.5281/zenodo.18366739), PUDL v61.0.0. Twenty half-year raw archives (2016–2025) passed published MD5, ZIP and recorded SHA256 checks; canonical filtered source SHA256 f8c540ba08e2adfc6040f2a8abcf1ccc902dfb2b9f430342ad871f838c18c9e2. Independent audit found 87,672 UTC slots, 87,377 usable (99.66%), 7 absent and 288 missing reported demand values. Seven source observations outside the grid were excluded. No target interpolation. See [history](../../results/C021/history/) and [cohort](../../results/C021/cohort/).

| Partition | Possible origins | Eligible origins |
|---|---:|---:|
| Train 2016–2021 | 52,415 | 50,794 |
| Validation 2022–2023 | 17,497 | 17,497 |
| Locked test 2024–2025 | 17,521 | 17,280 |

Each eligible origin has 168 positive reported history values and 24 positive targets; gaps and windows crossing partition boundaries are excluded. Target-hours are origin+1 through +24. Inputs end at origin−2 hours. Deterministic America/Chicago calendar coordinates include DST and holidays. No realized future weather, price or operator forecast enters learned features. The source is a revised retrospective archive, and publication lag is a proxy, not proven vintage availability. See [manifest](manifest.md) and [frozen carousel](carousel.md).

## Validation

All fourteen candidates completed and independently passed target identity, prediction ordering, metric and scale checks on 419,928 matched target rows. Six beat daily persistence. Validation-only selection froze three qualifying finalists, with no test feedback.

| Rank | Model | MAE (MW) | WAPE (%) |
|---:|---|---:|---:|
| 1 | L02 residual ridge | 2153.069 | 4.298 |
| 2 | L01 direct ridge | 2160.806 | 4.314 |
| 3 | T03 CatBoost | 2226.265 | 4.444 |
| 4 | T01 XGBoost | 2234.643 | 4.461 |
| 5 | T02 LightGBM | 2236.972 | 4.466 |
| 6 | D03 residual MLP | 2452.924 | 4.897 |
| 7 | R02 GRU | 2641.237 | 5.273 |
| 8 | R03 LSTM | 2733.837 | 5.458 |
| 9 | A01 attention | 2908.896 | 5.807 |
| 10 | D01 MLP 72h | 2990.933 | 5.971 |
| 11 | R01 RNN | 3110.068 | 6.209 |
| 12 | D02 MLP 168h | 3167.172 | 6.323 |
| 13 | C01 CNN | 3281.277 | 6.551 |
| 14 | C02 TCN | 3354.774 | 6.697 |

Daily validation baseline MAE 2566.488 MW; weekly 4527.857 MW; archived operator 1319.186 MW. Full precision [leaderboard](../../results/C021/selection/leaderboard.csv) and [per-candidate evidence](../../results/C021/verified/). Representation A/B differs, so this is a recipe comparison rather than a pure architecture ablation. One seed and fixed budgets do not establish universal superiority of ridge over neural networks.

## Locked test

Refit only L02, L01 and T03 once on 68,291 eligible 2016–2023 origins; scaler used 69,881 unique reported training hours. Evaluate on 17,280 locked origins and 414,720 matched target rows. All candidate and baseline audits passed, and operator coverage was complete. MAE/RMSE/bias in MW equivalent; WAPE = 100 × sum absolute error / sum observed demand.

| Model | MAE | RMSE | WAPE (%) | Bias |
|---|---:|---:|---:|---:|
| Archived ERCOT operator* | 1248.269 | 1751.070 | 2.299 | +418.925 |
| L02 residual ridge | 2104.131 | 2998.377 | 3.874 | −591.002 |
| L01 direct ridge | 2109.008 | 2996.017 | 3.883 | −596.119 |
| T03 CatBoost | 2305.026 | 3330.473 | 4.244 | −718.344 |
| Daily persistence | 2521.134 | 3642.626 | 4.642 | −24.522 |
| Weekly persistence | 4619.757 | 6487.366 | 8.507 | −44.082 |
| Last available load | 7354.967 | 9714.678 | 13.543 | −13.813 |
| Calendar climatology | 10395.298 | 11574.278 | 19.141 | −10344.474 |

*Operator day-ahead reference, not proven equal-issuance or equal-information comparison. None of the learned recipes beats it.

L02 reduces pooled MAE by 16.54% vs daily and 54.45% vs weekly. Direct ridge has marginally better RMSE, and the small MAE difference does not establish statistical significance. Negative bias and extreme-load behavior are material limitations.

| L02 lead | MAE (MW) | WAPE (%) |
|---:|---:|---:|
| 1h | 1156.254 | 2.130 |
| 6h | 1911.679 | 3.520 |
| 12h | 2209.364 | 4.068 |
| 24h | 2629.618 | 4.841 |

Peak of 24-hour target window MAE: L02 2654.994, L01 2718.413, T03 2819.134, daily 2919.403, operator 1495.088 MW. In the high-demand subset (actual ≥80,000 MW), L02 MAE 2036.869 vs daily 1404.587 on 5,616 target rows, with L02 bias −1946.179 MW. Its overall improvement therefore does not establish robustness during extreme demand. Holiday and DST features are present and date logic tested; separate holiday-only performance and event-specific coverage were not quantified. Overlapping target windows are not independent observations. No uncertainty calibration or prospective 2026 performance tested.

## Compute and usable deliverables

L02 final fit 0.597487 seconds and L01 0.699247 seconds on CI, 4,248 parameters each, 33,997-byte model file each. CatBoost 202.348406 seconds, 2,400 trees / 38,400 leaves / 5,857,635 bytes reported by fit. Timing excludes CI overhead and is not a hardware-independent guarantee.

- [Durable models and evidence](../../results/C021/final/): two ridge binaries, 24 CatBoost JSON files, scale/fit metadata, complete metrics/peak/subsets, artifact IDs/digests, inference fixtures and SHA256 manifest.
- [Inference documentation](inference.md) and [Rust inference CLI](../../src/bin/electricity_predict.rs). All three saved artifacts reproduce first test-origin forecasts through CLI (24 values each); full saved-model reload parity passed for all 414,720 predictions per finalist. Truncated input rejected for ridge.
- [Locked test workflow](https://github.com/sguzman/aevral/actions/runs/46175760651), [independent final audit](https://github.com/sguzman/aevral/actions/runs/46176652392), [regression checks](https://github.com/sguzman/aevral/actions/runs/46176208912). Earlier audit retry corrected a first-origin boundary bug in the inference CLI only. No model refit or test rescore was made after results. Full prediction archives are retained as CI artifacts with 90-day retention; durable model/evidence files and frozen source identity support reconstruction after expiry.

## Stopping decision

This bounded ERCOT pilot is complete. Recommend L02 as the simplest baseline-improving research model for retrospective/experimental inference, not for safety-critical grid operation. No deployment, real-time data acquisition, new grids or next-domain acquisition was performed. Unemployment claims remains a separately authorized future direction pending its own specific protocol.
