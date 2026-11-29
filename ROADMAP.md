# Roadmap

## C001: Weather / neural fundamentals

Initial milestone (steps 1–7) **complete**. [Final report](campaigns/001-neural-weather/REPORT.md). Step 8 architecture comparisons were completed separately in C002; probabilistic predictions and GPU acceleration remain future research. The 2023–2025 test set is now exposed.

1. Bootstrap ontology, campaign protocol and transparent neural primitives.
2. Acquire and fingerprint annual KSEA observations, 2000–2025. Audit coverage, gaps, report timing and units.
3. Construct leakage-safe hourly examples and chronological partitions; test boundary and missing-data behavior.
4. Evaluate persistence, daily seasonal persistence and training-only climatology.
5. Train a one-hidden-layer MLP with 24 direct outputs and a temperature-only input window. Report MAE/RMSE by lead time and season.
6. Compare input windows and feature groups on matched validation cases: temperature history, calendar, dew point, wind and pressure. Document marginal effects and ablations.
7. Freeze selected model and evaluate the untouched test set once; publish plots, configs and limitations.
8. Compare recurrent, convolutional and attention models, then probabilistic predictions and GPU acceleration.

## C002: Architecture comparison

**Complete.** [Final report](campaigns/002-architecture/REPORT.md): dense, recurrent, convolutional and attention models; optimization and seed sensitivity; independent 2026 holdout. Both previous test periods are now exposed.

## C003–C015: Fixed-data temperature research program

**Complete.** [Program and benchmark contract](campaigns/TEMPERATURE-PROGRAM.md) · [Final C015 report](campaigns/015-tournament/REPORT.md) · [Numerical archive](results/C015/final/). All 96 final tournament evaluations measured and independently audited; P13 won with 1.29559°C retrospective pooled MAE. Earlier documented resource blocks remain in the historical records. No additional fixed-data campaign is authorized.

## C016–C018: Deployment bridge

Approved: [reusable Rust interfaces, persistent model artifacts and weather CLI, bounded KLAX deployment and transfer test](campaigns/DEPLOYMENT-PROGRAM.md). **Complete.** [LAX report](campaigns/018-lax/REPORT.md): P13 0.918250954153°C MAE, independently verified; exact frozen model and distribution parity, CLI artifact reload, and live 24-hour forecast archived. Completed KSEA research remains frozen. Next-domain proposal: high-dimensional point-in-time macroeconomic forecasting; precise target and manifest pending approval.

## C019: Global temperature predictability pilot

Approved 2026-11-28: bounded 12-location pilot before multiresolution research. [Frozen manifest](campaigns/019-global-pilot/manifest.md) · [Candidate registry](campaigns/019-global-pilot/stations.csv) · [Long-term 169-place atlas roadmap](campaigns/global-temperature-atlas/ROADMAP.md). Compare absolute error, baseline-relative skill and calibrated uncertainty using existing recipes. **Complete.** [Final report](campaigns/019-global-pilot/REPORT.md): 11 independently verified model experiments; Honolulu P13 0.668764°C MAE. Broader atlas expansion remains deferred.

## C020: Multiresolution forecasting

**Closed 2026-11-28, negative result.** All 100 fits and independent audits passed; 0/60 MR improvements. [Final numerical archive](results/C020/final/). [Stopping decision and interim negative results](campaigns/020-multiresolution/PARKED.md) · [Frozen manifest](campaigns/020-multiresolution/manifest.md). Ten previously modeled stations, 2024 and 2025 retrospective folds, five fixed MLP configurations (72h, width-matched control, 14d, 91d, 364d). Test whether older coarse history reduces errors without increasing the cohort or changing the optimizer. No additional atlas stations or P13 refits.

## C021: Electricity demand forecasting

**Complete 2026-11-28.** [Final report](campaigns/021-electricity-demand/REPORT.md) · [Durable models and audited results](results/C021/final/) · [Inference CLI](campaigns/021-electricity-demand/inference.md). All 14 validation recipes and three locked-test finalists independently verified. Residual ridge L02 wins with 2,104.131 MW MAE and 3.874% WAPE on 2024–2025, 16.54% lower MAE than daily persistence; archived operator remains better. No further grid expansion or tuning authorized.

## C022: Weather prediction market edge discovery (paper only)

**Approved 2026-11-28.** [Manifest](campaigns/022-weather-market-edge/manifest.md) · [Initial contract snapshot](campaigns/022-weather-market-edge/snapshot.csv). Ordered phases: fixed-hour temperature (active), daily high, daily low, daily rain, monthly rain, monthly snow. Source/settlement and market history probe first; no actual orders or money. Test calibrated predictive skill and cost-adjusted hypothetical positions; preserve timestamped predictions and outcomes. No proven edge yet.

Current C022 checkpoint: event-day payout joins now verify 111/111 test contracts with zero mismatches; 93 valid 30-minute transaction marks cover all 25 test city-days. The frozen 20/15/25 physical carousel completed as an exploratory local evaluation. Model results and fee-sensitive transaction-price scenarios are in `results/C022/cohort/carousel/`; no executable asks were verified, so actual hypothetical positions remain zero. The official CFTC Nov 19 filing with RTMA terms and NOAA HRRR archive availability for each frozen target date are now recorded. A decoded Nov 23 RTMA analysis matched all five official rounded resolution values at the published/candidate grid points; the other four locations still need multi-date parity. HRRR decoding works for one date but is not scored. Exact first trading date, multi-date grid validation, HRRR/NBM evaluation, broader probabilistic model families, executable asks, prospective ledger, and the first GitHub Actions run of the revised workflow remain outstanding.

## Deferred candidate: Unemployment claims

Deferred by the user in favor of C022; no specific protocol or acquisition approved.

## Later campaigns

Cross-station transfer; spatial weather inputs; prospective forecast ledger; climate, economics, finance, energy and culture. Other domains remain deferred.

## Completion criteria for C001 initial milestone

Reproducible data identity and coverage report, passing model/data tests, comparable baseline and neural validation results, locked test evaluation, and a public report. Negative neural skill is a legitimate outcome.
