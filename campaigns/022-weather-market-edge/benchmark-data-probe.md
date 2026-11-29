# C022 benchmark forecast data probe — updated 2026-11-29

## HRRR availability and decoding

The frozen 13:00 America/Chicago target is 19:00 UTC. For each date Nov 16–27, the same-day 12Z HRRR surface forecast at F+7 targets 19Z. The 12/12 archive objects were published before the 18:30Z cutoff; the frozen inventory records Last-Modified, object size and cutoff margin.

The indexed HRRR `TMP:2 m above ground:7 hour fcst` field was decoded at all five locked city coordinates. RTMA settlement parity was checked on the matching 19Z analysis. The acquisition workflow is `.github/workflows/c022-guidance.yml`; reproducible source URLs, byte ranges and SHA-256 hashes are archived in `results/C022/guidance/forecast-source-manifest.csv`.

## Grid-point verification

The multi-date parity gate passed **60/60** (five cities × twelve dates). Every candidate point produced the exact official ForecastEx rounded resolution value after Kelvin-to-Fahrenheit conversion and half-away-from-zero rounding.

- `results/C022/guidance/rtma-grid-parity.csv`: all 60 rows are `match`.
- `results/C022/guidance/hrrr-point-forecasts.csv`: 60 HRRR point forecasts, all five cities.
- `campaigns/022-weather-market-edge/grid-point-corroboration.md`: grid identifiers/centers and independent public broker contract-detail corroboration.

New York's point is in the CFTC-filed terms. The four other points are corroborated by public broker contract-detail pages and 12-date official-resolution parity, but ForecastEx's own location-list/Resolution Display artifact has not yet been archived. The points are sufficiently validated for this locked research cohort; do not describe the broker pages as the official exchange registry.

## HRRR score

The frozen supplemental scoring recipe is `campaigns/022-weather-market-edge/score-hrrr.py`, with a reproducible GitHub Actions workflow at `.github/workflows/c022-score-hrrr.yml`. Run 46205289292 succeeded and archived scores under `results/C022/guidance/hrrr-score/`.

On the 25-city-day exploratory test:
- HRRR base predictive-mean MAE 1.832°F; calibrated MAE 1.836°F.
- HRRR base CRPS 1.3842°F and log loss 3.2006; calibrated CRPS 1.4256°F and log loss 5.0516.
- Trend-3 calibrated remains better on CRPS/log loss (1.2991°F / 2.6935), while HRRR base narrowly improves MAE by 0.026°F.
- Raw unadjusted HRRR deterministic MAE is 1.921°F with +0.459°F forecast-minus-observed bias.

The test cohort had already been inspected during the initial carousel evaluation. This is an exploratory comparison, not an independent confirmatory holdout. The market transaction-mark benchmark materially outperformed the model probabilities overall; no outsized edge is established. The transaction archive contains paired last trades, not executable bid/ask quotes.

## Contract rules and regime date

ForecastEx's [Nov 19, 2026 CFTC self-certification](https://www.cftc.gov/filings/ptc/ptc11192656037.pdf) contains the RTMA hourly specification and New York point. The earlier [Aug 27, 2026 filing](https://www.cftc.gov/filings/ptc/ptc08272622381.pdf) references Weather Underground. Nov 23 is the conservative observed regime boundary used for the locked market cohort; an explicit official notice stating the first effective trading date has not been located. Do not pool pre-boundary market prices with the RTMA regime.

## Deferred

NBM, boosting, broader model families, longer retrospective backfill, and market blends remain deferred until the prospective ledger has enough observations and any required official metadata is preserved. No daily schedule or automatic chat continuation is configured. See [current C022 status](STATUS.md).
