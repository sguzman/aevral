# C023 final report — bounded retrospective physical research closed

2026-12-02. User authorized completion before C024. No market edge established.

## Evidence and results
- Three-year HRRR archive: 36 months, 1096 days, 3288 fields, 26304 temperature values. Offline manifests and Cartesian coverage checked. Native target matched 1093 days; three spring DST quarantines; May 23 2023 excluded for late object modification. Native target revision unknown and distinct from historical display/settlement.
- Twelve frozen Rust models, 706 training /176 calibration /184 retrospective dates; 2208 matched finite predictions. Two unit tests passed. All six weather models beat all six physical controls on CRPS. Best weather_lags10 1297.596052 vs ridge1 2407.647565 MW, 46.10% reduction. Best weather MAE 3472.186423 vs physical weekday_lag2 3205.569949 MW (8.32% worse). Best RMSE 3945.036976 vs 4175.405871 MW. Weather raw point bias negative; calibration offsets it. Weather_lags10 interval width 7450.24 vs ridge1 15179.29 MW; 80% intervals overcover.
- Exploratory paired circular block bootstrap: 72 contrasts, all 36 CRPS intervals positive across 7/14/28-day blocks. Weather_lags10 vs ridge1 14-day gain 1110.05 MW [899.20,1354.45]. Conditional on fixed fits and exposed cohort; not multiplicity-adjusted. Exact statistical reproduction passed.
- Final threshold audit: all 96 model/threshold rows valid, 120 reliability rows, 1472 predictions per model (17664 total); two tests passed and exact original prediction/metric/coverage parity passed. Strict exceedance 50–85 GW in 5 GW steps. Best weather_lags10 mean Brier 0.0329495538625 vs ridge10 0.060041026675 (45.12% reduction). All six weather models beat all six physical controls on pooled Brier. Descriptive pooled reliability ECE weather_lags10 0.01943861165, ridge10 0.03443444295; weather_lags1 0.01723459118. Threshold counts 177,154,127,112,94,71,24,0 out of 184; 85 GW no events, 50 GW only seven non-events. Dependent thresholds and dates, not independent contracts. No selection for deployment from exposed cohort.
- Earlier operator benchmark sparse, descriptive only. Historical first-release settlement identity and market data rights remain unresolved. Archive Last-Modified is not certified operational availability. No market prices, replay, profit, orders, account access or GPU. Prospective evaluation remains deferred, not completed.

## Durable evidence
- [Weather provenance and corpus](weather-vintage-lock.md)
- [Model protocol and statistical findings](weather-model-lock.md)
- [Threshold protocol](threshold-audit-lock.md)
- [Integration audit](../../results/C023/weather-join-audit/)
- [Weather model results](../../results/C023/weather-baselines/)
- [Threshold results](../../results/C023/threshold-audit/)

## Disposition
Close the authorized bounded retrospective physical campaign; market-edge gate remains blocked and prospective confirmation deferred. No further C023 fitting or acquisition unless separately authorized. Next user-approved C024: multicity city-temperature exotic architecture and ensemble discovery. First audit existing architecture inventory and data/cohort exposure, then freeze roadmap before implementation. Candidate families iTransformer, PatchTST, spatial Graph WaveNet, Chronos-2, Mamba, copula joint trajectories, additional literature candidates; compare identical-input controls, standalone and ensemble contribution including P13, climate diversity. Rust CPU-only unless explicitly changed; pretrained runtime feasibility separately gated. No C024 implementation yet.
