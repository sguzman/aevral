# Cross-domain market opportunity queue — 2026-11-28 CT

User direction: immediate paper-only edge discovery using Aevral's model zoo, expanding beyond climate. Historical backtesting and new timestamped predictions take priority over a mandatory prospective collection period. This is a research queue, not authorization for actual orders or an assertion of an edge.

## Prioritized discovery queue

| Priority | Family | Candidate target | Market evidence | Aevral connection |
|---|---|---|---|---|
| 1 | Daily temperature | Honolulu daily high/low | Historical Robinhood Honolulu high, Jan 28 2026; ForecastEx historical daily high/low | C019 PHNL P13 MAE 0.668764 C (hourly forecast, not daily-high MAE) |
| 2 | Electricity | ERCOT daily peak hourly total system load | Kalshi KXTXERCOTPEAKD | C021 residual ridge L02 and broader model zoo; retrain against ERCOT target and benchmark operator |
| 3 | Temperature | Other C019 predictable stations with matching contract histories | Robinhood/ForecastEx, Kalshi, Polymarket weather listings | C019 station atlas; C018 LAX; C022 |
| 4 | Travel | Daily nationwide TSA passenger screenings | Kalshi KXTSAD; weekly KXTSAW | Calendar, seasonal, autoregressive baselines and model zoo |
| 5 | Gasoline | AAA national regular gasoline average, daily/weekly | Kalshi AAA gas markets | Smooth time series, oil/wholesale covariates; verify historical AAA data access |
| 6 | Labor | Weekly initial and continuing claims | Kalshi KXJOBLESSCLAIMS, KXCONTCLAIMS | Seasonal/econometric and ML methods; first-release vintages |
| 7 | Macro | CPI, PCE, payrolls, unemployment, GDP | Kalshi economics listings | Lower event frequency; harder to assess quickly |

## Evidence links

- Honolulu historical Robinhood: https://robinhood.com/us/en/prediction-markets/climate/events/honolulu-daily-temperature-high-january-28-2026-jan-28-2026/
- Honolulu historical ForecastEx context: https://weather.weatherclimatehumansystems.org/honolulu-phnl.html
- ERCOT: https://kalshi.com/markets/kxtxercotpeakd/texas-ercot-peak-electricity-demand
- TSA: https://kalshi.com/markets/kxtsad/daily-tsa-passenger-screenings/kxtsad-26nov28
- Gasoline: https://kalshi.com/economics/gas-price-predictions
- Initial claims: https://kalshi.com/markets/kxjoblessclaims/weekly-initial-jobless-claims/kxjoblessclaims-26dec03
- Kalshi data: https://institutional.kalshi.com/data

## Research gates

First confirm contract series, exact settlement definition, source data rights/availability, historical market coverage, and chronological information availability. Honolulu is historically verified but current availability and station/settlement equivalence are not established. Do not assume airport temperatures match a contract using a grid point.

Build matched event/horizon datasets; evaluate simple baselines and existing model zoo, including P13 where suitable, with probabilistic calibration on training/validation only. Compare standalone models and pre-specified market-correction ensembles against same-timestamp market probabilities. Use Brier/log loss, calibration, coverage, and non-executable price sensitivity after fees where supported. Lower physical MAE is not a guarantee of lower probabilistic loss or positive net returns. Separate event-level dependence and exposed exploratory cohorts from untouched tests. Reject weak candidates quickly; no mandatory 30-day waiting period for exploration. No actual money, positions, orders, or simulated fill claims from transaction marks.

Next suggested execution: inventory Honolulu daily high/low archives and ERCOT series history; continue existing C022 immediate experiments without rewriting frozen results. No new campaign execution or scheduled task was launched by this queue.
