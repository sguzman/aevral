# C022 fixed-hour temperature carousel lock

Frozen 2026-11-28 before C022 model scoring. This is a small exploratory physical
forecast comparison, not a claim that the market cohort or rules have a longer
verified history.

## Cohort, cutoff, and partitions

- Target: each city's official hourly settlement value at 13:00 America/Chicago
  (19:00 UTC), on local dates Nov 16–27, 2026.
- Issue cutoff: 12:30 America/Chicago (18:30 UTC). A feature observation is
  eligible only when its row publication timestamp is at or before this cutoff
  and its valid time is before the target. The official target-hour value is
  label-only.
- Train: Nov 16–19 (20 city-days). Calibration: Nov 20–22 (15 city-days). Test:
  Nov 23–27 (25 city-days). No date crosses partitions. No test result tunes a
  recipe or calibrator.
- Keep the current hourly settlement regime separate from pre-Nov-23 market
  contracts. The precise official effective notice and city grid registry still
  require verification.

## Frozen model carousel

1. Persistence: last published rounded-F observation available by cutoff.
2. Recent trend-3: ordinary least-squares line through the last three eligible
   hourly observations, extrapolated to target valid time.
3. Recent trend-6: same recipe using the last six eligible observations.

Each model's predictive distribution is its empirical training residual
distribution (target rounded F minus its deterministic forecast). To prevent a
training case from supplying its own forecast residual, each training residual
is generated from the deterministic recipe, which has no fitted parameters.
For the calibrated variants, add the mean residual from the 15 calibration
city-days to the point forecast and to each residual draw. No scale or model
selection is fit on calibration. Round simulated outcomes half away from zero;
derive all strike probabilities from this one distribution so they are
monotone in strike. These simple recipes are intentionally bounded for the
small cohort. P13, boosting, HRRR/NBM, and market blends are excluded until
point-in-time compatible data and a larger calibration sample are available.

## Locked evaluation

- Report test city-day count, MAE, discrete-temperature log loss, CRPS, and
  central 50%/80% interval coverage for each base and mean-bias-calibrated
  variant. Use epsilon 1e-6 only when taking log loss.
- For contracts with a valid official payout and a pre-cutoff transaction mark
  no more than 30 minutes old, compare the calibrated model's YES probability
  with the raw YES transaction mark using Brier score and log loss. First
  average threshold scores within city-day, then average across city-days;
  strikes are correlated outcomes, not independent samples. These are marks,
  not executable quotes.
- As a separate sensitivity only, apply the locked +$0.05 net-edge threshold,
  one largest-edge contract per city-day, and $0.00/$0.02 fee scenarios to the
  paired transaction prices. Report candidate count, expected value, realized
  mark-price P&L sensitivity, and drawdown sensitivity. This is not an order,
  fill, position, or executable-return estimate.
- No fill, position, realized-return, or executable-edge claim is permitted.
  The hypothetical position ledger remains at zero without independently
  observed executable YES and NO asks.

This sample is too small for a robust market-edge conclusion. Report it as
exploratory and retain all city-days, including abstentions and missing marks.

## Supplemental HRRR benchmark recipe frozen 2026-11-28

This supplemental candidate uses a fixed operational guidance product rather
than tuning on the already-scored test outcomes. The existing Nov23–27 test
labels and baseline scores have already been inspected, so its comparison is
reported as exploratory and does not constitute a second untouched holdout.

- Source: NOAA CONUS HRRR 12 UTC cycle, `TMP:2 m above ground`, forecast hour
  7, valid 19 UTC. The public S3 object's recorded `Last-Modified` must remain
  before the issue cutoff; `results/C022/source/hrrr-availability.csv` records
  12/12 objects 326.43–330.12 minutes before cutoff.
- Decode the forecast grid's nearest point to each settlement center. The
  New York center is specified in the CFTC-filed terms. Other candidate
  centers remain provisional until their RTMA grid points reproduce the
  official hourly resolution values exactly; exclude a city if parity fails.
- Convert HRRR Kelvin directly to Fahrenheit. Use its forecast error on the
  20 training city-days as an empirical discrete residual distribution. The
  calibrated variant adds only the mean residual from the 15 calibration
  city-days and centers the training residual draws. No test-based tuning,
  scaling, or model selection is permitted.
- Reuse the locked physical and market metrics, scoring only city-days and
  same-regime 30-minute transaction marks with verified payouts. A transaction
  mark is still not an executable quote.
- Do not fit a market-plus-model calibrator on the 15-day physical calibration
  fold: no same-regime market history is available there. It remains pending
  a separate prospective calibration set.

This specification does not assert that the candidate city mapping or
decoded forecast has passed validation. P13 and boosting remain a separate
compatibility investigation; no hourly fit is authorized by their existing
daily-temperature scores alone.


## Verification addendum — 2026-11-29 (recipe unchanged)

The supplemental HRRR recipe above was executed on the frozen cohort. Its source and output evidence is archived in `results/C022/guidance/hrrr-score/`; GitHub Actions run 46205289292 succeeded. HRRR base predictive-mean MAE was 1.832°F, calibrated MAE 1.836°F; trend-3 calibrated remains better on CRPS/log loss. This is exploratory because the locked test cohort was already inspected.

The candidate grid-point gate now passes 60/60 exact RTMA rounded-resolution comparisons across five cities and twelve dates. Public broker contract-detail pages also reproduce all five candidate grid identifiers/centers; the exchange's own location-list artifact remains unarchived. See `grid-point-corroboration.md`. No candidate failed parity.

The market mark benchmark still outperformed the models overall. No outsized edge is established, and all position counts remain zero because no executable asks were available. Next phase-1 step is a manual, target-blind 30-day prospective 13:00 CT ledger; no scheduled chat continuation or daily workflow is configured.
