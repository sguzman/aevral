# C022 30-day prospective evaluation lock

Status: prepared before the first live prospective issue. This lock supplements, and does not change, the retrospective cohort or model recipes.

## Window and issue protocol

- Start date: first date on which the manual issue workflow successfully commits a forecast before cutoff. The Nov 28 market display had no model forecast and is excluded; no backfill.
- Window: 30 consecutive calendar days from that first successful issue date. Missing issue days remain missing; they are never backfilled.
- Target: 13:00 America/Chicago (19:00 UTC), across the five locked cities.
- Forecast cutoff: 12:30 CT (18:30 UTC).
- The issue timestamp and actual target lead are recorded. The recommended 12:15 CT trigger produces roughly a 45-minute forecast horizon; the closing transaction-mark benchmark is captured at 12:30 CT (30 minutes before target). This is deliberately an earlier forecast versus the later closing market, not an equal-time 30-minute comparison. Report actual lead seconds from the committed package.
- Issue trigger is manual. The same-day 12Z HRRR +7 field must be published; the workflow must start at least five minutes before cutoff and commit the forecast before cutoff.
- Feature data is frozen as of the recorded `issued_at_utc` timestamp, not merely the later 12:30 CT market cutoff. Any observation published after issue time is excluded even if it arrives before cutoff. The 12:15 CT recommended issue gives a 45-minute forecast lead.
- The production data cutoff is the recorded issue timestamp: no target-day observation published later than issuance may enter the forecast. The same-day HRRR field must also have been published before issuance.
- The forecast package is immutable after issue. Market marks and eventual outcomes are stored in separate subdirectories/workflows.

## Frozen model set

Evaluate all eight variants for every city; do not select a winner mid-window:

1. Persistence — base and calibrated
2. Trend-3 — base and calibrated
3. Trend-6 — base and calibrated
4. HRRR same-day 12Z +7 — base and calibrated

Training residuals and calibration offsets remain those frozen from the C022 retrospective train/calibration partitions. No hyperparameter tuning, model replacement, per-city selection, or ensemble construction during the window. Any code correction that changes forecasts requires a new explicitly approved window; it must not silently rewrite prior forecasts.

## Market observation protocol

- After cutoff, capture the latest paired transaction for each 13:00 CT contract whose timestamp is at or before cutoff and no more than 30 minutes old.
- Require the public pairs archive's Last-Modified timestamp to be at or after cutoff; otherwise fail closed and retry manually later.
- The mark is a last-trade proxy, not an executable bid or ask.
- Compare each model probability with the paired YES/NO transaction marks at 0¢ and 2¢ fee assumptions.
- A proxy candidate requires at least 5¢ edge after the fee assumption. Select at most one highest-edge contract per city, model variant, and fee scenario.
- No executable asks are currently available. All live position/fill counts remain zero; proxy signals must never be described as trades or realized executable returns.

## Outcomes and scoring

Once official hourly settlement values are published, archive them separately from the pre-cutoff forecast and post-cutoff market folders. Never modify the locked forecast package.

Report:
- Physical forecast: MAE of distribution mean, CRPS, bias, and 50%/80% interval coverage.
- Contract probability: Brier score and log loss for each model versus the paired transaction-mark benchmark.
- Proxy signals: number of candidate/abstain days, side accuracy, and mark-proxy P&L under 0¢/2¢ fee assumptions. Label these as non-executable sensitivity only.
- Coverage by city, date, model, and variant; missing marks and missing issues remain explicit.

Do not claim an edge from a single city or a model selected after inspecting the same 30-day window. Any apparent winner is only a candidate for a new forward validation.

## Minimum evidence for a conclusion

A 30-day report is considered adequately populated only if it contains:
- At least 20 successfully issued forecast dates.
- At least 100 matched settled contracts with valid pre-cutoff transaction marks.
- At least 15 issue dates represented for each city.

If any threshold is missed, report the campaign as inconclusive/insufficient. Do not extend the window automatically; ask for explicit approval before adding more dates.

## Completion gate

At the end of the window, produce a reproducible report comparing all eight variants with persistence, trend baselines, and the transaction-mark benchmark. Only after that report may the project decide whether phase 1 found an edge or should be closed as insufficient. Daily-high, daily-low, rain, and snow campaigns remain deferred until the user reviews the phase-1 report.
