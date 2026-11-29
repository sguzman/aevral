# C022 prospective issue runbook

## Fixed protocol

- Target: 13:00 America/Chicago (19:00 UTC).
- Market cutoff: 12:30 America/Chicago (18:30 UTC).
- HRRR input: same-day 12Z cycle, F+7, valid at 19Z.
- Market mark: latest paired transaction at or before cutoff, no more than 30 minutes old.
- Market prices are transaction proxies, not executable YES/NO asks. Every run records zero executable quotes and zero positions.
- Forecast engine uses frozen train/calibration residuals and does not read target-day settlement outcomes.

## Manual issue

There is no scheduled job and no chat auto-continuation.

When explicitly asked to issue a forecast on the target date, update/create `results/C022/prospective/issue-trigger.txt` with exactly one line containing the target date as `YYYYMMDD`. That push triggers `.github/workflows/c022-prospective-issue.yml`. Alternatively, use the workflow's manual `workflow_dispatch` input.

The acquisition step refuses to run unless:
1. The target date is today in America/Chicago.
2. The same-day 12Z HRRR +7 object is available.
3. The run starts at least five minutes before the 12:30 CT cutoff.
4. All five cities have six or more observations published before cutoff.
5. The HRRR field identity and last-modified timestamp are valid.

The workflow refuses to overwrite an existing target date and refuses to push if the forecast commit misses the pre-cutoff margin. If the cutoff has passed, do not backdate; wait for the next target date.

## After settlement

Do not add actual outcomes to the forecast package. Once the official ForecastEx hourly resolution values are published, archive them in a separate settlement/evaluation step and score the locked forecast. Keep forecast and outcome artifacts separate. Never infer an executable fill from a paired transaction print.
