# Roadmap

**2026-12-01 decision:** Restore Rust as the primary implementation; archive the incomplete Common Lisp migration. CPU-only research continues under the existing C022 paper-only scope after restoration verification. Earlier historical GPU proposals are not active authorizations. See [restoration and continuation](RESTORATION.md).

## C023: ERCOT physical demand research

**Closed, bounded retrospective physical scope.** [Final report](campaigns/023-ercot-market-edge/FINAL.md). Weather CRPS gain 46.1%, synthetic threshold Brier gain 45.1%; market edge not demonstrated, permissions and settlement gates unresolved. C022 also closed (see its market coverage closeout); historical active labels below are superseded.

## C024: Multicity exotic forecasting architectures

**Active — high-level planning complete, P00 ready.** [Research roadmap](campaigns/024-multicity-exotics/ROADMAP.md) · [Prior evidence and literature inventory](campaigns/024-multicity-exotics/INVENTORY.md) · [Finite execution queue](campaigns/024-multicity-exotics/experiment-queue.csv). Eight core city stations, two transfer-only candidates; nine native families, graph and foundation feasibility, local/global transfer, ensemble and joint trajectory comparison. CPU Rust, 650 new fits ceiling including controls and calibration; no markets/GPU. Next P00 source/cohort/exposure and parity gate; freeze exact phase manifest before execution. No new scores yet.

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

**Approved 2026-11-28; phase 1 active.** [Manifest](campaigns/022-weather-market-edge/manifest.md) · [Prospective lock](campaigns/022-weather-market-edge/prospective-lock.md) · [Current status and results](campaigns/022-weather-market-edge/STATUS.md) · [Grid-point corroboration](campaigns/022-weather-market-edge/grid-point-corroboration.md) · [Frozen cohort rules](campaigns/022-weather-market-edge/cohort-lock.md). Ordered phases: fixed-hour temperature (active), daily high, daily low, daily rain, monthly rain, monthly snow. No actual orders or money.

Historical phase-1 evidence is now archived: 111/111 payout joins verified, zero mismatches, two post-close prints quarantined, and 93 fresh lead-30 transaction marks across 25 test city-days. The five RTMA points passed 60/60 exact rounded-value parity checks across twelve dates. HRRR 12Z+7 was decoded for all five cities and scored on the frozen train/calibration/test partitions. HRRR base predictive-mean MAE was 1.832°F, narrowly ahead of trend-3 calibrated MAE 1.858°F, but trend-3 remains better on CRPS/log loss. The transaction-mark benchmark materially outperformed model probabilities overall; no outsized edge is demonstrated. Transaction marks are not executable asks, so executable positions remain zero.

The Nov 19 CFTC filing contains the RTMA hourly terms; Nov 23 remains the conservative observed market-regime boundary, but an explicit official effective-date notice and ForecastEx's own five-city location-list artifact have not yet been archived. Four non-NYC points are corroborated by broker contract-detail pages and exact multi-date parity. The locked test cohort has already been inspected, so all retrospective model comparisons are exploratory.

The target-blind prospective forecast engine, issue-time feature filtering, pre-cutoff acquisition, and separate post-cutoff market capture passed historical GitHub Actions integration tests. The issue stage locks 40 forecast distributions and 7,640 strike probabilities using only features published by the recorded issue timestamp; the post-cutoff stage selected 24 historical marks and generated 384 comparisons / 80 proxy rows, with zero executable positions. Manual-only issue and market-evaluation workflows plus a [runbook](campaigns/022-weather-market-edge/prospective-runbook.md) are in place. Next: prioritize immediate historical edge discovery and a city × hour × lead × model matrix. The 30-day prospective lock is optional independent validation, not an exploration gate. No backdating or scheduled chat continuation. See the [cross-domain market opportunity roadmap](campaigns/022-weather-market-edge/market-opportunity-queue.md) and [market-correction discovery](campaigns/022-weather-market-edge/edge-discovery-20261128.md).
## Queued cross-domain market research (paper only)

[Durable candidate queue, desktop catalog, city/hour screening and research gates](campaigns/022-weather-market-edge/market-opportunity-queue.md). Candidates: temperature city-hour matrix and daily high/low (Honolulu historical, active listing unconfirmed; Singapore cross-venue candidate), ERCOT peak demand, TSA screenings, gasoline, jobless claims and macro indicators. Planning only; no new training campaigns launched. Rank by matched market-relative probability skill, not MAE alone.

## Deferred candidate: Unemployment claims

Deferred by the user in favor of C022; no specific protocol or acquisition approved.

## Later campaigns

Cross-station transfer; spatial weather inputs; climate, economics, finance, energy and culture. Other domains remain deferred.

## Completion criteria for C001 initial milestone

Reproducible data identity and coverage report, passing model/data tests, comparable baseline and neural validation results, locked test evaluation, and a public report. Negative neural skill is a legitimate outcome.
