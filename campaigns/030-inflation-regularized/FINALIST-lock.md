# C030 — frozen development finalists (2026-12-09 UTC)
Selection from locally executed M05 matched tournament, winners.csv blob 616123ef36b6c56ff4f66f6e24a5d84ad7b3ad5e; independent CI replay pending. Lock now without further tuning or outcome access. Exact monthly endpoint MoM pp, existing targets and horizons. Carry best C030 recipe per target/horizon and C028 overall leader plus fixed B01 controls fixed_0p2/latest; deduplicate by target,horizon,family,recipe. Overall development winner is identified in winners.csv. C028 frozen selection blob 4db4cb6cb5d5ac01598b997a2aa11e70a85d77e6. No additional fitting authorized within C030 (1200/1200 attempted). Any final prediction-only refits need a separately budgeted later campaign; no assessment score until C039 under existing program lock. C028 already exposed 2021–2026 assessment, not a fresh holdout.
| Target | Horizon months | C030 finalist | C028 leader | Mature rows | Outcome-free assessment keys |
|---|---:|---|---|---:|---:|
| Headline | 1 | m01/intercept | b02/ar1_ridge0 | 251 | 68 |
| Headline | 3 | m01/intercept | b02/ar1_ridge1 | 249 | 66 |
| Headline | 6 | m01/macro_ridge100 | b01/mean12 | 246 | 63 |
| Headline | 12 | m01/quarterly_ridge10 | b02/ar12_ridge1 | 240 | 57 |
| Headline | 24 | m01/quarterly_ridge10 | b01/median12 | 228 | 45 |
| Core | 1 | m01/quarterly_ridge10 | b03b/arima100 | 251 | 68 |
| Core | 3 | m03/quarterly_huber_ridge | b01/trimmed12 | 249 | 66 |
| Core | 6 | m01/intercept | b02/ar1_ridge0 | 246 | 63 |
| Core | 12 | m01/intercept | b02/ar1_ridge1 | 240 | 57 |
| Core | 24 | m01/monthly_ridge10 | b02/ar6_ridge01 | 228 | 45 |
Counts independently derived from B00 preassessment.csv and assessment-features.csv in registered archive 16316426979: 2428 eligible mature label rows (including 148 mature gap rows, all available <=2021-01-01); 598 outcome-free assessment keys. This is label maturity eligibility, not final feature eligibility or refit execution. Future final preprocessing is fit only on eligible mature rows.
C030 recipe source blobs: src/bin/c030_ridge.rs 9bf064cd037f1fa89303a9f41221eebccefb5777; src/inflation/regularized.rs a491f59ee79c838f201aab424276bf72f4177d2b; src/bin/c030_robust.rs 7135bdc4be6f5e736d45c823c6b5036b40fa2f2f; src/inflation/robust_pls.rs 74ec52a5d13ec7a1e4b61252f3a2319fb8670935. M01/M03 experiment locks unchanged. Exact data archive identities in M05 executable. No assessment outcomes accessed.
