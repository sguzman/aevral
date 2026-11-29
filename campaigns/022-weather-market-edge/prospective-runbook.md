# C022 prospective issue runbook

The pre-registered evaluation criteria are in [prospective-lock.md](prospective-lock.md).

## Fixed protocol

- Target: 13:00 America/Chicago (19:00 UTC).
- Forecast lock cutoff: 12:30 America/Chicago (18:30 UTC).
- HRRR input: same-day 12Z cycle, F+7, valid at 19Z.
- Market mark: latest paired transaction at or before cutoff, no more than 30 minutes old.
- Market prices are transaction proxies, not executable YES/NO asks. Every evaluation records zero executable quotes and zero positions.
- Forecast engine uses frozen train/calibration residuals and does not read target-day settlement outcomes.

## Step 1 — issue the forecast before cutoff

There is no scheduled job and no chat auto-continuation.

When explicitly asked to issue a forecast on the target date, update/create `results/C022/prospective/issue-trigger.txt` with exactly one line containing the target date as `YYYYMMDD`. That push triggers `.github/workflows/c022-prospective-issue.yml`. Alternatively, use the workflow's manual `workflow_dispatch` input.

Recommended trigger time: **12:15 CT**. The exact `issued_at_utc`, data cutoff, and `issue_lead_seconds` are stored in the forecast package. A 12:15 trigger typically yields about a 45-minute model horizon to the 13:00 target; the closing transaction-mark benchmark is fixed at 12:30 (30 minutes before target). This is intentionally an earlier forecast compared with the later closing market, not an equal-time 30-minute-versus-30-minute comparison. Report the actual recorded horizon, never assume it was exactly 30 minutes. The acquisition step refuses to run unless:
1. The target date is today in America/Chicago.
2. The same-day 12Z HRRR +7 object is available.
3. The run starts at least five minutes before the 12:30 CT cutoff.
4. All five cities have six or more observations published by the recorded issue timestamp.
5. The HRRR field identity and last-modified timestamp are valid, and the HRRR object was published before the recorded issue timestamp.

The issue workflow deliberately does **not** fetch market pairs. It filters observations and HRRR publication metadata to the actual issue timestamp, then commits the 40 forecast distributions and the full -50°F to 140°F strike-probability curve before cutoff. The recorded issue lead is preserved in every forecast and threshold-probability row. It refuses to overwrite an existing target date and refuses to push if the forecast commit misses the pre-cutoff margin. If the cutoff is missed, do not backdate; wait for the next target date.

## Step 2 — capture final market marks after cutoff

After 12:30 CT, once the ForecastEx paired-trade archive has a `Last-Modified` timestamp at or after the cutoff, update/create `results/C022/prospective/market-trigger.txt` with the same `YYYYMMDD` target date. That push triggers `.github/workflows/c022-prospective-market.yml`. Alternatively, use its manual `workflow_dispatch` input.

This second workflow:
- Verifies the immutable pre-cutoff forecast evidence.
- Reads the daily pairs archive only after cutoff.
- Selects the latest transaction for each 13:00 CT contract with timestamp at or before cutoff and age no greater than 30 minutes.
- Evaluates those marks against the already-committed probability curve.
- Writes only to `market-evaluation/`; it never modifies the forecast package.

If the archive has not refreshed through cutoff, the workflow fails closed. Retry manually later. Paired trades are not executable asks; proxy signals are hypothetical comparisons only.

## After settlement

Do not add actual outcomes to the forecast package. Once the official ForecastEx hourly resolution values are published, archive them in a separate settlement/evaluation step and score the locked forecast. Keep forecast, market marks, and outcomes in separate evidence folders. Never infer an executable fill from a paired transaction print.
