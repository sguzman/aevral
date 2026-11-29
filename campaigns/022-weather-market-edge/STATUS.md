# C022 current status — 2026-11-29

## Decision

Phase 1 (fixed-hour temperature at 13:00 America/Chicago / 19:00 UTC) remains active. The retrospective cohort is scored, but its test window is only five dates and was inspected during model selection; all comparisons are exploratory. No outsized prediction-market edge has been demonstrated. Keep the project paper-only.

The Nov 28 item is a user-captured market display with an unverified timestamp; no model forecast was issued for that target, so it must not be backfilled. The next eligible prospective target is Nov 29 at 13:00 CT if the issue workflow is triggered in time. The same-day 12Z HRRR +7 file is required; no prospective forecast has yet been issued.

## Verified research state

- Official ForecastEx payout join: 111/111 matched; zero mismatches.
- Two post-close transaction prints are quarantined.
- Locked test: 25 city-days, 93 valid lead-30 transaction marks.
- 60/60 RTMA grid-point parity checks passed: five cities × twelve dates (Nov 16–27), exact match to ForecastEx's rounded hourly resolution values.
- HRRR archive: 12/12 same-day 12Z +7 files were published before the 18:30Z cutoff; recorded margins were more than five hours.
- Four non-NYC grid centers are corroborated by public broker contract-detail pages and by 60/60 parity. The official ForecastEx location-list artifact itself has not yet been archived. See [grid-point corroboration](grid-point-corroboration.md).
- CFTC's Nov 19 self-certification contains the RTMA hourly terms and New York point. The earlier Aug 27 filing references Weather Underground. Nov 23 is the observed regime boundary used by the cohort; no separate official notice explicitly stating the first effective trading date has been located. Do not pool earlier market prices as if they were RTMA-regime prices.

## Retrospective scores

All values below are on the same 25-city-day exploratory test window.

| Model / variant | MAE °F | CRPS °F | Log loss |
|---|---:|---:|---:|
| Persistence calibrated | 2.480 | 1.8100 | 5.0065 |
| Trend-3 calibrated | 1.858 | **1.2991** | **2.6935** |
| Trend-6 calibrated | 3.562 | 2.4977 | 6.4891 |
| HRRR 12Z+7 base | **1.832** | 1.3842 | 3.2006 |
| HRRR 12Z+7 calibrated | 1.836 | 1.4256 | 5.0516 |

Raw, unadjusted HRRR deterministic forecast MAE was 1.921°F with +0.459°F forecast-minus-observed bias. The residual-distribution base version applies the training residual distribution, which improves its predictive-mean MAE to 1.832°F. HRRR base narrowly beats trend-3 calibrated on MAE by 0.026°F, but loses on CRPS and log loss; calibration did not help. This is not a robust model win.

Market comparison:
- HRRR calibrated market Brier: 0.2058; log loss: 0.5989.
- Transaction-mark benchmark: Brier 0.07865; log loss 0.29675.
- The transaction-mark benchmark is much better on this small test. These are paired last-trade marks, not executable asks.
- HRRR's $0.05-edge transaction-price sensitivity produced 24 candidate city-days and +$8.93 expected value at zero fee, but realized sensitivity was -$1.72. With a $0.02 fee, 23 candidate days, +$8.40 expected value, and -$2.10 realized sensitivity. These are not executable returns; executable positions remain zero.
- A post-hoc San Francisco / trend-6 slice looked slightly better than the market marks (Brier 0.0504 vs 0.0546; log loss 0.2108 vs 0.2302), but it is only five city-days / 19 contracts and was discovered after examining the test. Treat as a lead to monitor prospectively, not an edge or model-selection basis.

## Prospective ledger implementation

- `campaigns/022-weather-market-edge/prospective.py` builds eight forecast distributions per city (persistence, trend-3, trend-6, HRRR; base and calibrated) from frozen train/calibration residuals. It reads no settlement outcomes for the target date.
- `campaigns/022-weather-market-edge/acquire-prospective.py` fetches only observations published by cutoff, same-day HRRR 12Z+7, and paired transaction marks no later than the 12:30 CT cutoff and at most 30 minutes old. Timestamp comparisons preserve nanoseconds.
- Transaction marks are explicitly non-executable proxies. The scripts hard-code zero executable quotes and zero executable positions.
- Historical dry-run workflow: `.github/workflows/c022-prospective-test.yml`.
- End-to-end acquisition dry-run: `.github/workflows/c022-prospective-acquisition-test.yml`.
- These workflows are manual/push CI only; there is no scheduled chat continuation or scheduled daily forecast job. A separate manual issue workflow is pending successful integration tests.

## Next actions

1. Finish and verify the historical acquisition integration test and target-blind forecast test.
2. Add a manual-only GitHub Actions issue workflow. It must refuse to run outside the same-day window (after the 12Z HRRR +7 object is published and at least five minutes before 12:30 CT), refuse overwrites, and commit the locked forecast package before cutoff.
3. Start the 30-calendar-day prospective ledger on the next eligible date. Do not backdate Nov 28. Preserve every model variant; do not select a winner from the retrospective test.
4. Record settlement only after the official result is published. Compare model probabilities with transaction marks; without independent executable asks, keep all positions at zero.
5. Do not begin daily-high, daily-low, rain, or snow phases until phase 1 has an audited report or is documented insufficient.

## Durable evidence

- [HRRR/RTMA guidance](../../results/C022/guidance/)
- [HRRR benchmark scores](../../results/C022/guidance/hrrr-score/)
- [Frozen carousel scores](../../results/C022/cohort/carousel/)
- [C022 manifest](manifest.md)
- [C022 frozen cohort and scoring rules](cohort-lock.md)
- [C022 supplemental HRRR lock](carousel-lock.md)
