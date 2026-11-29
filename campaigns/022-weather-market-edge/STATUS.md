# C022 current status — 2026-11-29

## Decision

Phase 1 (fixed-hour temperature at 13:00 America/Chicago / 19:00 UTC) remains active and paper-only. The retrospective cohort is scored, but its five-day test window was inspected during model research; all retrospective comparisons are exploratory. No outsized prediction-market edge has been demonstrated.

The Nov 28 item is a user-captured market display with an unverified timestamp; no model forecast was issued for that target, so it is excluded and must not be backfilled. The next eligible target is Nov 29 if the issue workflow is explicitly triggered in time.

## Verified retrospective state

- ForecastEx payout join: 111/111 matched; zero mismatches.
- Locked test: 25 city-days, 93 valid lead-30 paired transaction marks.
- RTMA grid parity: 60/60 exact rounded-value matches across five cities and twelve dates (Nov 16–27).
- HRRR: 12/12 same-day 12Z+7 objects were published before the 18:30Z cutoff.
- Four non-NYC grid centers are corroborated by public broker contract-detail pages and exact multi-date parity. The exchange's own location-list/Resolution Display artifact is not yet archived; see [grid-point corroboration](grid-point-corroboration.md).
- CFTC's Nov 19 self-certification contains the RTMA hourly terms and New York point. Nov 23 is the conservative observed market-regime boundary; no separate official notice explicitly stating the first effective trading date has been located.

## Retrospective scores

All values are on the same 25-city-day exploratory test window.

| Model / variant | MAE °F | CRPS °F | Log loss |
|---|---:|---:|---:|
| Persistence calibrated | 2.480 | 1.8100 | 5.0065 |
| Trend-3 calibrated | 1.858 | **1.2991** | **2.6935** |
| Trend-6 calibrated | 3.562 | 2.4977 | 6.4891 |
| HRRR 12Z+7 base | **1.832** | 1.3842 | 3.2006 |
| HRRR 12Z+7 calibrated | 1.836 | 1.4256 | 5.0516 |

Raw, unadjusted HRRR deterministic MAE was 1.921°F with +0.459°F forecast-minus-observed bias. The residual-distribution base version improves predictive-mean MAE to 1.832°F. HRRR base narrowly beats trend-3 calibrated on MAE by 0.026°F, but loses on CRPS and log loss; calibration did not help. This is not a robust model win.

Market comparison:
- HRRR calibrated Brier: 0.20580452; log loss: 0.59885132.
- Transaction-mark benchmark: Brier 0.07865114; log loss 0.29675283.
- Transaction marks materially outperformed the HRRR probabilities. These are paired last-trade marks, not executable asks.
- HRRR's $0.05-edge transaction-price sensitivity produced 24 candidate city-days and +$8.93 expected value at zero fee, but realized sensitivity was -$1.72. With a $0.02 fee, 23 candidate days, +$8.40 expected value, and -$2.10 realized sensitivity. These are non-executable proxy sensitivities, not returns.
- A post-hoc San Francisco / trend-6 slice looked slightly better than market marks (Brier 0.0504 vs 0.0546; log loss 0.2108 vs 0.2302), but it is only five city-days / 19 contracts and was discovered after inspecting the test. Do not promote it as an edge or use it to select a model.

## Prospective ledger implementation

The evaluation is pre-registered in [prospective-lock.md](prospective-lock.md); operating steps are in the [runbook](prospective-runbook.md).

- `prospective.py` builds eight forecast distributions per city (persistence, trend-3, trend-6, HRRR; base and calibrated) plus a 7,640-row strike-probability curve (-50°F to 140°F). It uses frozen train/calibration residuals and does not read target-day settlement outcomes.
- `acquire-prospective.py` filters target observations and HRRR publication time to the actual issue timestamp (not merely the 12:30 market cutoff). Production issue mode deliberately defers market pairs until after cutoff. The exact forecast lead is recorded in seconds.
- `capture-market-marks.py` runs after cutoff, verifies the pairs archive has refreshed through cutoff, and selects the latest paired transaction per contract in the 30-minute window. `evaluate-market-proxies.py` compares those marks with the already-locked probability curve without modifying the forecast package.
- Forecast engine dry-run: [run 46208014205](https://github.com/sguzman/aevral/actions/runs/46208014205) passed.
- Acquisition integration: [run 46208014193](https://github.com/sguzman/aevral/actions/runs/46208014193) passed.
- Post-cutoff market integration: [run 46208014164](https://github.com/sguzman/aevral/actions/runs/46208014164) passed with 24 marks, 384 comparisons, 80 proxy rows, and zero executable positions.
- Manual issue workflow: `.github/workflows/c022-prospective-issue.yml`; manual post-cutoff market workflow: `.github/workflows/c022-prospective-market.yml`. Both are explicit-trigger only (trigger files or manual dispatch), not scheduled. Neither has been run on a live target.
- Additional CI checks passed: [production issue-time boundary test](https://github.com/sguzman/aevral/actions/runs/46208191380) verifies 40 distributions and 7,640 threshold probabilities with no post-issue feature leakage; [deferred-market acquisition test](https://github.com/sguzman/aevral/actions/runs/46208193835) verifies no market data enters the pre-cutoff package.
- The forecast package is committed before cutoff; final transaction marks are captured after cutoff in a separate `market-evaluation/` folder. All proxy signals remain non-executable; executable quotes and positions are zero.
- There is no scheduled chat continuation or scheduled daily forecast job.

## Next actions

1. On Nov 29, if explicitly requested, issue the first forecast around **12:15 CT** using `results/C022/prospective/issue-trigger.txt`. Do not backdate Nov 28.
2. After 12:30 CT, trigger `results/C022/prospective/market-trigger.txt` once the pairs archive's Last-Modified is at or after cutoff. If it has not refreshed, retry manually later.
3. After official settlement is published, add a separate settlement/evaluation step. Keep forecast, market marks, and outcomes separate.
4. Run the 30-calendar-day prospective window without mid-window model selection. A conclusion requires at least 20 issue dates, 100 matched settled contracts, and 15 dates per city; otherwise report insufficient and request approval before extending.
5. Do not begin daily-high, daily-low, rain, or snow phases until phase 1 has an audited prospective report or is documented insufficient.

## Durable evidence

- [HRRR/RTMA guidance](../../results/C022/guidance/)
- [HRRR benchmark scores](../../results/C022/guidance/hrrr-score/)
- [Frozen carousel scores](../../results/C022/cohort/carousel/)
- [C022 manifest](manifest.md)
- [C022 frozen cohort and scoring rules](cohort-lock.md)
- [Grid-point corroboration](grid-point-corroboration.md)
