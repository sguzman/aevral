# C032 development finalist lock — 2026-12-10 UTC
Based on actual local M05 tournament, 146 recipes/task,122640 matched predictions. Executed and committed script blob e2d1665118e9f0a5ad3756ebf68f2d1b78e79974. M05-local.sha256 freezes all four outputs; CI exact-byte replay 48445052816 pending. No more fits authorized in C032. Preserve prior campaign finalist locks.
| Target | Horizon | C032 finalist | Prior overall leader | Overall development leader |
|---|---:|---|---|---|
| Headline | 1 | t02/combined_et_s137 | b02/ar1_ridge0 | t02/combined_et_s137 |
| Headline | 3 | t02/combined_et_s42 | m01/intercept | t02/combined_et_s42 |
| Headline | 6 | t02/combined_rf_s42 | b01/mean12 | t02/combined_rf_s42 |
| Headline | 12 | t02/combined_et_s42 | m01/quarterly_ridge10 | t02/combined_et_s42 |
| Headline | 24 | t02/combined_et_s42 | m01/quarterly_ridge10 | m01/quarterly_ridge10 |
| Core | 1 | t03/combined_gb_d1_r32_e005 | f02/quarterly_dfm3_q025 | t03/combined_gb_d1_r32_e005 |
| Core | 3 | t03/combined_gb_d1_r32_e005 | m03/quarterly_huber_ridge | t03/combined_gb_d1_r32_e005 |
| Core | 6 | t01/combined_cart_d1 | f02/quarterly_dfm3_q1 | t01/combined_cart_d1 |
| Core | 12 | t03/combined_gb_d1_r32_e005 | f03/favar5_01 | t03/combined_gb_d1_r32_e005 |
| Core | 24 | t04/combined_additive_s8 | m01/monthly_ridge10 | m01/monthly_ridge10 |
Retain best C032, prior overall, fixed B01 fixed_0p2/latest controls, deduplicated. Keep both original forest seeds for any selected forest recipe as seed-sensitivity controls, without selecting on assessment outcomes. For probabilistic comparisons retain both joint quantile stump recipes and their unconditional training quantile baselines, separately from point winners. No claim of superiority or final refit. Mature label counts inherited from C030/C031 (2428 preassessment incl148 gap, per target h1/3/6/12/24 251/249/246/240/228; 598 outcome-free assessment keys 68/66/63/57/45 per target). Feature and state eligibility for final refitting not yet demonstrated. C028 assessment previously exposed.
Source blobs:
- t01 src/inflation/cart.rs 557e387fa6779a8b0a2bde059746c34a77fa9672; src/bin/c032_cart.rs d070fc7712a58eb3ed3be390e0408830f66d4e4d
- t02 src/inflation/forest.rs 75335ba196c0e2ca7052102b2230922adc7533b3; src/bin/c032_forest.rs 851662ebfdfe4358f04cf7ab69f37ca9540c7b25
- t03 src/inflation/boost.rs 0c04f50795e7377ffd513c535077dfb2b309dd5e; src/bin/c032_boost.rs db7d36891de5b5e233b23c0cb065885194dfa89c; shared CART blob above
- t04 src/inflation/quantile_additive.rs fb8463e8d162e69184af53d3cf19b8a6d47f4544; src/bin/c032_quantile_additive.rs 089eaa4572b58e4a23570b532e3fdf7be7fdeb81
- Shared src/inflation/regularized.rs a491f59ee79c838f201aab424276bf72f4177d2b
See M01–M04 lock files and evidence archives. All results development-only.
