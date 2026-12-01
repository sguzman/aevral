# C023 — ERCOT daily peak electricity demand market edge

Authorized by user 2026-12-01: paper-only research, CPU, Rust forecasting runtime; Python standard-library acquisition/verification glue as in C022. No account access, orders, deposits, actual money or GPU. C022 bounded weather campaign closed; its evidence is immutable.

## Target and sources

Kalshi KXTXERCOTPEAKD daily series (not annual KXTXERCOTPEAK). Candidate target highest hourly ERCOT total system load, MW, on local operating date. Do not assume strict threshold, rounding, reporting version, day boundaries or cutoff until exact contract rules and first release are verified. Sources:
- https://kalshi.com/markets/kxtxercotpeakd/texas-ercot-peak-electricity-demand
- https://docs.kalshi.com/api-reference/market/get-series
- https://docs.kalshi.com/api-reference/market/get-markets
- https://docs.kalshi.com/api-reference/historical/get-historical-markets
- https://www.ercot.com/gridinfo/load
- https://www.ercot.com/gridinfo/load/load_hist
- https://www.ercot.com/static-assets/data/news/content/peak-demand-home.htm
- https://www.ercot.com/gridmktinfo/dashboards/systemwidedemand
- https://kalshi-public-docs.s3.amazonaws.com/kalshi-data-terms-of-service.pdf

ERCOT's integrated hourly peak is not an instantaneous maximum; monthly archives may incorporate revisions. First release and forecast issue timestamps must be verified independently. C021 operator benchmark and residual ridge are candidate methodology only, no transfer of fitted coefficients. Public interface access and permitted storage/reuse must be confirmed; no authentication or evasion. Store only minimal aggregate acquisition diagnostics in public repo initially, not raw Kalshi market datasets or contract text.

## Ordered gates

1. Market discovery: public GET series, historical cutoff, paginated recent/historical market roster. Record response identity, statuses, counts, date coverage, result availability and strike schema; identify rules/source URLs. Bound first probe to 60 pages per tier, explicit truncation. Probe ERCOT load pages and daily report candidate, distinguish HTML from data. No score or label assumptions.
2. Confirm precise settlement rule and matching first-release ERCOT hourly data; compare each binary settlement to independent outcome, report revision differences and DST 23/25-hour days; freeze date cohort before scores. Check permitted data usage before storing raw datasets.
3. Point-in-time data: historical actual load, calendar (weekday, holiday), weather forecast vintages and ERCOT operator load forecast vintages. Publication cutoff enforcement; proposed primary 10:00 America/Chicago on target day, secondary prior-day evening and midnight, subject to coverage freeze before fitting. Never use realized target-day peak as feature. Separate forecast availability and settlement truth.
4. Rust model tournament: seasonal/calendar persistence, autoregression/ridge, weather/calendar regression, operator hourly trajectory peak, C021-style operator residual correction, applicable trees and ensembles. Compare physical MAE/CRPS and calibrated probabilities to market-only matched marks. Chronological training/calibration/untouched holdout; date-block inference, not correlated strikes. Freeze recipes before evaluation; no tuning on exposed test.
5. Frozen policy historical replay: date-level risk cap, fee and adverse-price sensitivities, explicit abstention; transaction marks are not executable fills. No proof of edge from sparse outcomes. Report coverage, uncertainty and limitations; stop on insufficient data rather than fabricate or force an edge.

Initial status: source discovery implemented; exact terms, usage rights, actual API availability and market coverage pending execution. No forecasts yet.

## Source permission checkpoint

See [source-permission-gate.md](source-permission-gate.md). Discovery passed, market API acquisition suspended pending applicable permission. Physical ERCOT source feasibility may proceed independently only after verifying data-use terms. First-release settlement identity remains unverified.
