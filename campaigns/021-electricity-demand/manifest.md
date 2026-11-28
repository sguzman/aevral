# C021 — Hourly electricity demand forecasting

Authorized 2026-11-28. Next domain: electricity demand; unemployment claims deferred until after this campaign. C020 research is closed, no additional weather model fits.

## Research question and pilot scope

Predict the hourly electricity load of the Electric Reliability Council of Texas (EIA balancing authority code ERCO), using a direct 24-hour forecast from hourly issuance times. Texas is a bounded first target selected for its large, recognizable grid, strong seasonal variation, and relevance of peak demand. Do not expand to other grids until the pilot is assessed. Demand is grid-system load calculated from metered net generation less interchange, not total end-user consumption including all behind-the-meter generation. Hourly energy MWh over a one-hour interval is numerically equivalent to mean MW for that interval; retain source units, and label correctly. Report pooled MAE in MW equivalent, RMSE, WAPE, bias, lead 1/6/12/24 and peak-load error. Report skill relative to daily and weekly seasonal persistence and training-only calendar climatology.

## Source identity and acquisition gate

Official EIA-930 documentation: https://www.eia.gov/electricity/930-content/about.html (hour-ending data, reporting delays, BA identity). Use versioned unprocessed EIA archive at https://doi.org/10.5281/zenodo.18366739 (Catalyst Cooperative/PUDL, v61.0.0), not a later mutable snapshot. Initially probe 2025 half1 and half2 files and inspect archive members, headers, UTC hour-ending timestamps, units, ERCO identity, missing/duplicate rows, demand and operator forecast coverage. Record published MD5, downloaded SHA256, exact member names, bytes, and raw-to-filtered transformations. No credentials required. Do not silently substitute a different archive. Once schema is verified, acquire 2016–2025 half-year files, cache once in CI, persist inventory and checksums and retain filtered source snapshot artifacts. Potential 87,672 hourly slots before filtering across ten years; actual coverage must be measured. Do not interpolate missing or anomalous targets. Flag structural changes, DST and extreme load changes; retain legitimate extreme events. Data from the fixed archive may contain retrospective revisions: this is not a real-time vintage benchmark.

## Forecast information contract

Origin is the UTC hour-ending issuance time; primary input load ends at origin minus two hours (conservative availability assumption given typical EIA publication around one hour after operating-hour end, not proof of historical availability). Targets are origin+1 through +24 hours. Calendar encodings derived from UTC and America/Chicago local hour, weekday, DST and known-in-advance US holidays. Use only historical demand and known calendar features initially. No realized future weather, generation, price, revised future indicators, or operator forecast feature in main carousel. The archived operator day-ahead forecast is a separate benchmark on matched target-hours, with availability/day-ahead timing caveats; do not claim equal issuance or operational superiority without timestamp evidence. Future weather forecasts may be a separately justified feature campaign. Daily/weekly persistence must reference observations available at issuance; if a daily lag for a later lead would exceed the cutoff, use the earlier day's value. Explicitly test all lag boundaries. 

## Chronological protocol and model carousel

Proposed partitions before inspection of model results: 2016–2021 training, 2022–2023 validation, 2024–2025 locked retrospective test. Entire 24-label window must fall in its designated period; fit scalers on training only; after model selection, one deterministic refit on 2016–2023 and one test evaluation per frozen finalist. Preserve 2026 for later prospective or independent evaluation, not initial tuning. No random train/test split. Match all recipes to the same eligible origins, labels and baselines; report coverage and exclusions, including peak demand, holiday and extreme regime periods. Exact candidate architecture hyperparameters, training budgets, seed policy, features and selection rules will be frozen in a separate carousel manifest before fitting. Start with load-only baselines, then linear/ridge, autoregressive/seasonal statistical, boosted trees, MLP, recurrent (GRU/LSTM), convolutional and attention families using existing Rust implementations where feasible; bounded runtime, no new dependencies without need, preserve existing Nix environment. Compare accuracy, compute, model size, robustness, and forecast calibration if probabilistic models are included. Do not presume neural networks win.

## Stages and acceptance

1. Source probe, no training: verify provenance and actual source schema. Commit evidence.
2. Full frozen historical acquisition and independent cohort audit. Implement tested availability-safe features and baselines.
3. Bounded validation model carousel; publish all candidates and failures, select on validation only.
4. Locked finalist assessment; independently verify targets, predictions, units, metrics, and feature causality. Persist reproducible CLI/model artifacts, source fingerprints, reports and exact splits. Stop at completed pilot. Decide on any grid expansion or deployment after results. Unemployment claims remains a future campaign, not concurrent work.

No electricity demand observations or results are claimed at this initial checkpoint.
