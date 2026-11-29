# C022 all-hour screening — 2026-11-28 CT

User approved prioritizing San Francisco if its low error holds. This is a physical-predictability screen, not a market-edge claim. All results exploratory; no actual trades.

## Cohort and method

Source: results/C022/cohort/observations.csv, Git blob 4a7718852778491d2ab2ab706a497b7e7ab762ed. For a common complete cohort across all 24 CT target hours and five cities, use November 17–19 training (15 city-days per hour), November 20–22 calibration (15), November 23–26 test (20). Exclude Nov 16 and 27 from this screen to avoid incomplete boundary hours. CT UTC-06:00 on these dates. Index by UTC timestamp and city across local-date boundaries. Target 30-minute lead (not a 24-hour forecast); predictors must be valid before target and published at/before cutoff. At least six eligible observations required. Use persistence and OLS trends from last three or six observations, empirical rounded-F residual distributions (hour-specific pooled train residuals), base and calibration-offset versions. CRPS computed from draws. 480 distinct test city-hour-date targets, 2,880 variant predictions, 720 aggregate city/hour/model/variant rows. Test cohort is exposed and has only four days; hours and models are correlated.

## All-hour results

Best single variant per city selected retrospectively by all-hour mean absolute error, with its separately fit hourly residual distributions:

| City | Variant | MAE F | CRPS F | Hours with any variant below 1 F MAE |
|---|---|---:|---:|---:|
| San Francisco | persistence base | 1.092361 | 0.791806 | 19/24 |
| New York | persistence base | 1.395833 | 1.007778 | 11/24 |
| Miami | persistence base | 1.556250 | 1.141806 | 9/24 |
| Las Vegas | persistence calibrated | 1.968750 | 1.401528 | 11/24 |
| Los Angeles | persistence calibrated | 2.033333 | 1.517500 | 10/24 |

SF illustrative post-hoc hourly minima: 01:00 CT 0.250 F (persistence base), 05:00 CT 0.300 F (trend6 base), 13:00 CT 0.333333 F (persistence calibrated), 23:00 CT 0.383333 F (trend6 calibrated), 00:00 CT 0.450 F (persistence base). These hours are physical targets, not verified listed contracts. Don't use this retrospectively selected schedule as a validated policy. The best fixed variant is also selected on the exposed test, not an unbiased estimate of future performance.

## Evidence and reproduction

- [Numerical archive](../../results/C022/hourly-screen/physical-metrics.csv), commit e1f6fcc776841f4a60ebaf8d7ad3db9370e0b35e.
- [Reproduction script](hourly-screen.mjs), commit fbe75739a23fda29edc74f23d164a21cca51b4c2. Standard Node.js, no npm packages. The numerical core was independently rerun in the available JS execution environment and byte-matched the persisted CSV. CLI wrapper not separately run in CI.
- To replay from repo root: `node campaigns/022-weather-market-edge/hourly-screen.mjs results/C022/cohort/observations.csv > /tmp/physical-metrics.csv`; compare with archived CSV.

## Next research work

SF first as a research candidate, retain the other cities as controls. Inventory actual hourly contract coverage and expand same-regime historical corpus; add matched market scores by city/hour and lead. Test applicable existing model zoo and point-in-time HRRR/NBM; compare with simple baselines and market-only and market-correction models. Freeze candidates before scoring an unused chronological test if available. No 30-day mandatory waiting gate; no assumption that low physical MAE implies an edge or actual profitability. No new live forecasts or full-scale training were performed in this screen.
