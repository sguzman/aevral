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

## All-hour market comparison — launched 2026-11-28 CT

- [Implementation](hourly-market-screen.py), commit 3ea6a8e9579b2e839885c1999b47396af4475ccf; [CI workflow](../../.github/workflows/c022-hourly-market-screen.yml), commit d042b76bf699542e06d00824700e0b56c6dee2ff; [first run](https://github.com/sguzman/aevral/actions/runs/46212650149).
- Re-download checksum-verified historical pairs Nov22–27 and daily settlement-price archives Nov23–26; filter five cities and all 24 CT target hours on Nov23–26. Match exact timestamps and official rounded temperatures, both payout sides, deduplicate pair IDs, quarantine after-close prints. Coverage at 15/30/60/120 min, each mark at most 30 minutes old. Score only 30-minute lead on the same physical screen cohort. Require exact overlap parity with earlier 13CT mark IDs and payouts.
- Six physical variants, market-only, and 18 fixed-weight (10%,25%,50%) market correction pools; group by city-target event, summarize overall/by city/by city-hour; preserve source rows, matched rows, scores and checksums. All exploratory; no tradable quotes/positions. CI will also replay the earlier Node physical screen byte-for-byte. First run pending at launch; do not assert results until verified. Next: inspect CI, report per-city coverage and matched probability results; then extend the physical corpus and model zoo. No scheduled task.

### First matched market screen — verified

[CI run 46212650149](https://github.com/sguzman/aevral/actions/runs/46212650149) succeeded, including byte-for-byte physical CSV replay and exact 13CT reference parity (112 marks across lead buckets, 86 outcomes). [First numerical archive](../../results/C022/hourly-market-screen/) persisted: 1,334 observed contracts; 975 payout-verified; 359 missing payouts; zero payout mismatches; two late prints quarantined. 817 matched lead-30 contracts / 247 city-hour-date events, 451 lead-15 marks; no lead-60/120 marks. Six standalone variants + 18 pools + market. All tested variants worse than market globally (market Brier .11287253 / log loss .37940510; best non-market Brier .11412002). SF market .11625639 / .38340472, best pool .11691374 / .38715832, best standalone .16906370 / .56584665 (146 contracts, 52 events); no citywide SF edge. Small post-hoc SF hour-specific leads at 01, 04, 05, 13, 14 CT. Las Vegas 10% calibrated persistence blend Brier .12068010 vs market .12203445; Miami 10% trend3 base blend .13290591 vs .13311742; both exploratory.

All 359 missing payouts occur at 16–23 CT, with complete payout parity at 00–15 CT. Suspect exchange business-date rollover, not established. V2 tests exact expiry-day or following-day payout archive with matching record business date, retains archive provenance, and still enforces both sides, label parity and reference parity. [V2 script](hourly-market-screen-v2.py) commit 5763fedeb98d159ef96670d947a130caa86b318a; [workflow](../../.github/workflows/c022-hourly-market-screen.yml) commit fc9a198b0edcb54c76dacee622988b6f18f8f528; [CI run 46212752112](https://github.com/sguzman/aevral/actions/runs/46212752112). V2 uses separate output directory to retain V1. Check run before claiming evening coverage. No live forecasts or trades. Full zoo remains pending.

### V2 evening recovery — verified, supersedes V1 for scoring

[CI run 46212752112](https://github.com/sguzman/aevral/actions/runs/46212752112) succeeded; [numerical archive](../../results/C022/hourly-market-screen-v2/) persisted. Recovered 271 additional verified payouts and 180 additional lead-30 marks at 16–23 CT. Now 1,246/1,334 payout verified, zero mismatches, 88 missing payouts (16:00 CT: 88), two late prints quarantined. 997 lead-30 matched contracts / 336 city-hour-date events; 595 lead-15 marks / 318 events; none at 60/120. Original 13CT parity retained.

Overall event-mean Brier/log loss: market .12463945/.40973495; best non-market (10% calibrated persistence pool) .12745178/.41629836; best standalone calibrated persistence .24657845/1.28706238. No overall edge.

| City | Matched contracts | Market Brier | Best non-market Brier |
|---|---:|---:|---:|
| SF | 179 | .13558803 | .13755637 |
| NYC | 236 | .09319281 | .09367665 |
| Miami | 188 | .13802166 | .13809062 |
| LA | 188 | .12388607 | .13087488 |
| Las Vegas | 206 | .13402219 | .13330231 |

Only Las Vegas marginally beats both market scores with a retrospectively selected 10% calibrated persistence blend; not validated. SF physical lead remains promising, but SF market is stronger than any single recipe tested across hours. SF illustrative post-hoc candidates: 13CT trend6 base .03977778 vs market .05717250 (4 dates/13 contracts); 14CT persistence base .04396296 vs .08978333 (4 dates/14 contracts); 18CT trend6 calibrated .09111111 vs .24747500 (2 dates/4 contracts). At 20CT market wins. Too few dates for selection or profitability claims. No executable quotes or positions.

Next: investigate remaining missing payout hour, extend historical physical corpus with confirmed RTMA point and point-in-time vintages, then evaluate actual P13/other zoo models on a separate chronology; no mandatory prospective wait. Preserve V1/V2 as exposed screens. No new model training or live forecast yet.

## Historical acquisition and 16CT settlement audit — 2026-11-28 CT

[CI run 46213025730](https://github.com/sguzman/aevral/actions/runs/46213025730): both jobs passed. [16CT raw payout diagnostic](../../results/C022/audit-16ct/) inspected all 88 missing contracts against checksum-verified Nov23–28 daily-price archives. All 88 had exactly two price rows (176 total), neither side has a final binary payout. The settlement-price fields are fractional and match end-price values in inspected rows; no final settlement inferred. Keep these contracts excluded from the payout-verified cohort. This explains the missing binary evidence, not the exchange's internal reason for omitting it.

[Exact-grid RTMA pilot](../../results/C022/rtma-history-pilot/): 72 indexed NOAA original-analysis fields across Oct15, Nov15, Nov24 UTC; 360 point observations (five cities), 120 official overlap values on Nov24, zero mismatches in rounded Fahrenheit AND raw Kelvin to reported 0.01K precision. Archive Last-Modified lag 2537–3146 seconds (42m17s–52m26s); retain archive and official publication clocks, conservative later-of availability for overlap. Source manifest includes byte ranges, message/index digests, metadata and decoder identity. No equivalence of earlier market settlement regimes asserted. [Acquisition script](rtma-history-pilot.py), commit b00377c2507af1b52507f3a702e816fe12632df2; [workflow](../../.github/workflows/c022-history-pilot.yml), commit 3efcc1a0e7a14dd30750cbfe13ff62a68752dc67.

Existing P13/MLP weather CLI uses 72 consecutive hourly station observations and complete origin covariates (see campaigns/018-lax/CLI.md), with different source/label semantics. RTMA temperature-only pilot is NOT a direct compatible P13 input. Do not fabricate missing weather fields or feed future observations. Adapt temperature-only applicable zoo recipes first, collect exact-grid covariates or rigorously timestamped station covariates for the covariate-dependent model recipes, and train against RTMA labels. Next: bounded contiguous retrospective corpus, freeze temporal training/calibration/assessment partitions; preserve the four-day market cohort as exposed research. No scheduled wait, no new model fit or live prediction in this iteration.

### Contiguous physical corpus launch

[28-day corpus lock](rtma-history-lock.md), commit 901c2937c470fc0f6bd92c7929f5d6d9218785a0; [four-shard workflow](../../.github/workflows/c022-rtma-history.yml), commit c94c53d5a0ed3fa9c25008b997b24f3713afbd98; [CI run 46213164549](https://github.com/sguzman/aevral/actions/runs/46213164549). Oct19–Nov15 UTC inclusive, 672 original fields / 3,360 target-grid city-hours expected, four 7-day shards, union verification required. Training/calibration/assessment dates frozen before retrieval. The run was queued at launch. Next inspect shard completion and union checks; implement compatible temperature-only zoo adapter and run chronological evaluation. Do not claim data or scores before successful verification.

### Contiguous corpus verified; first zoo launched

All 5 jobs of [46213164549](https://github.com/sguzman/aevral/actions/runs/46213164549) passed: 672 hourly fields / 3,360 unique city-hour rows, 28 complete UTC days. [Corpus archive](../../results/C022/rtma-history/). [Frozen initial zoo recipes](temperature-zoo-lock.md) and [evaluation run 46213521310](https://github.com/sguzman/aevral/actions/runs/46213521310) now in place. Nine recipes: four baselines, three ridge windows, existing Rust MLP and Dense adaptations, each locally fit and calibrated per city. Evaluate on older frozen physical holdout and separately on already exposed Nov23–26 CT market marks. No P13 claim, no invented covariates. Rust checks on implementation and exact rounding correction passed; dedicated evaluation run in progress. Next inspect run and report results; full zoo still pending.
