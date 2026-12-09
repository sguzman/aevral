# C031 — frozen development finalists (2026-12-09 UTC)
All 600 fit attempts consumed. Selection from actual local M05 tournament; exact script blob b1eb8345582b0f217d06d3502bb7c0e687d08661, four expected output hashes in M05-local.sha256, independent CI replay pending. Retain best C031 recipe per target/horizon, prior overall C028/C030 leader and B01 fixed controls fixed_0p2/latest; deduplicate by target,horizon,family,recipe. Preserve earlier campaign locks as well. No final refits or assessment scoring authorized within C031.
| Target | Horizon | C031 finalist | Prior overall leader | Overall development leader |
|---|---:|---|---|---|
| Headline | 1 | f03/bvar2_1 | b02/ar1_ridge0 | b02/ar1_ridge0 |
| Headline | 3 | f03/bvar2_1 | m01/intercept | m01/intercept |
| Headline | 6 | f02/quarterly_dfm3_q1 | b01/mean12 | b01/mean12 |
| Headline | 12 | f03/favar5_01 | m01/quarterly_ridge10 | m01/quarterly_ridge10 |
| Headline | 24 | f01/quarterly_pca3_ridge01 | m01/quarterly_ridge10 | m01/quarterly_ridge10 |
| Core | 1 | f02/quarterly_dfm3_q025 | m01/quarterly_ridge10 | f02/quarterly_dfm3_q025 |
| Core | 3 | f02/quarterly_dfm3_q025 | m03/quarterly_huber_ridge | m03/quarterly_huber_ridge |
| Core | 6 | f02/quarterly_dfm3_q1 | b02/ar1_ridge0 | f02/quarterly_dfm3_q1 |
| Core | 12 | f03/favar5_01 | m01/intercept | f03/favar5_01 |
| Core | 24 | f04/native_equal_ridge1 | m01/monthly_ridge10 | m01/monthly_ridge10 |
Maturity counts inherited unchanged from C030 lock and same verified cohort: per target horizons1/3/6/12/24 mature label counts251/249/246/240/228; outcome-free assessment keys68/66/63/57/45; total2428 mature labels including148 gap rows and598 outcome-free assessment keys. These are label-eligibility counts, not final feature/state eligibility or final refit proof. Final fitting would require separate budget and eligibility audit (especially availability of joint lag2 state at assessment origins). C028 assessment already exposed, not a new holdout; no scoring until C039.
Source blobs: f01 src/bin/c031_pca.rs 2b592402d9bef4a2db45966dab05e3583e7f3412; src/inflation/pca.rs ae1bcd49d595f7d63e380d5b2058eb9b02e91aef. f02 src/bin/c031_dfm.rs 6d452a2d983fc0cdc4835edf5e63b45aca40b48f; src/inflation/dynamic_factor.rs 34aa9ad2b1dd059c895d64f7900e1966b0c47f87. f03 src/bin/c031_bvar.rs 30995fc255375ac88c406cbbf8c6bd9862a6cf6d; src/inflation/bvar.rs 1949379342cabd5d5a2fbf5a52f70eaf315642c0. f04 src/bin/c031_native.rs fe5dc172d824ee53c8c339171f891f9b3b0cfaff; src/inflation/native_lags.rs 5af136a25ff5dbdd4abf978a9e179ae57422e674. Shared src/inflation/regularized.rs a491f59ee79c838f201aab424276bf72f4177d2b. See M01–M04 locks and immutable archives in tournament script. All results development-only.
