# C022 contiguous RTMA physical-history lock — 2026-11-28 CT

Authorized research: expand exact-grid physical history to enable the model zoo and rank SF against controls; paper-only, no market orders. No prospective waiting period.

Pilot CI 46213025730 passed 72 original NOAA analysis fields, 360 point observations, and all 120 exchange overlap rows (raw and rounded). Scope: 28 consecutive UTC dates Oct19–Nov15 2026 inclusive, 672 hourly fields and 3,360 point rows (5 cities), four non-overlapping 7-day shards. These dates predate the conservative Nov23 market-rule boundary; physical targets only, not claimed market-settlement history. Use the pilot's fixed five points, same decoder and source availability metadata. Store original NOAA grid TMP at 2m and rounded-F labels, no inferred quotes. Retain evidence and checksum manifests per shard. Do not overwrite earlier results.

## Frozen partitions
- Train target UTC dates Oct22–Nov4 inclusive (14 days); Oct19–21 are 72-hour history warmup.
- Calibration target UTC dates Nov5–9 inclusive (5 days).
- Physical assessment Nov10–15 inclusive (6 days). Prior acquisition smoke sampled Nov15 observations but no model scores; no model selection on this assessment. This is a new physical-history cohort, not a fresh market test. Existing Nov23–26 market results are exposed.
- For the primary 30-minute lead, require all predictor fields to be available by target minus 1800 seconds. NOAA object Last-Modified is the conservative archive-availability proxy, not proof of exchange publication. Use exact timestamps and preceding contiguous history across date boundaries; missing or late inputs abstain. Convert raw temperature from Kelvin and preserve strict rounded-F target. For clock features use explicit timezone conversion (America/Chicago); do not hardcode November offset across the November 1 DST change. Train-only preprocessing; no labels or features from future publication. Additional leads separate.
- First train simple models using temperature-only history and calendar features: persistence, trends, daily persistence, regularized autoregression/ridge, and applicable existing zoo members. Evaluate on common complete targets; distinguish actual model variants from newly adapted recipes. P13 deployment artifact expects 72 hourly station inputs plus origin weather covariates; it cannot be fed a temperature-only RTMA CSV without adapting model and retraining or acquiring compatible covariates. No fabricated features. Later collect those covariates and point-in-time forecast guidance.
- Report MAE, CRPS and calibration; matched market scores only on payout-verified same-regime contracts. No inference of profitability from physical MAE.

## Acceptance
Acquire all shards, validate exact UTC sequence and no duplicate city/valid time, ensure 672 fields and 3,360 rows, archive manifests and verify published clocks. If availability/identity fails, report missing or blocked rather than silently impute. No additional date expansion without reviewing this corpus; no recurring jobs.
