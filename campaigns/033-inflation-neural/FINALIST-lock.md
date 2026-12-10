# C033 frozen finalists — 2026-12-10 UTC
Local and CI tournament output SHA256 manifests match all four files byte-for-byte. Retain best neural candidate per task, C028–C032 prior champion, B01 fixed_0p2 and latest controls, plus the alternate initialization seed for each selected neural architecture/block. Deduplicate by target/horizon/family/recipe. Preserve earlier locks (including forest seed and quantile controls). No new fits, no assessment outcome scoring. Final maturity and causal feature eligibility must be verified before any separate final refits.
| Target | Horizon | Neural finalist | Prior champion | Overall development champion |
|---|---:|---|---|---|
| Core | 1 | n02/factor_lstm_h4_s137 | t03/combined_gb_d1_r32_e005 | t03/combined_gb_d1_r32_e005 |
| Core | 3 | n03/cpi_attention_h4_s137 | t03/combined_gb_d1_r32_e005 | t03/combined_gb_d1_r32_e005 |
| Core | 6 | n04/factor_mixer_h4_s137 | t01/combined_cart_d1 | n04/factor_mixer_h4_s137 |
| Core | 12 | n02/factor_lstm_h4_s137 | t03/combined_gb_d1_r32_e005 | t03/combined_gb_d1_r32_e005 |
| Core | 24 | n02/factor_gru_h4_s137 | m01/monthly_ridge10 | m01/monthly_ridge10 |
| Headline | 1 | n04/factor_mixer_h4_s42 | t02/combined_et_s137 | t02/combined_et_s137 |
| Headline | 3 | n04/factor_ssm_h4_s42 | t02/combined_et_s42 | n04/factor_ssm_h4_s42 |
| Headline | 6 | n04/factor_mixer_h4_s42 | t02/combined_rf_s42 | t02/combined_rf_s42 |
| Headline | 12 | n03/factor_attention_h4_s137 | t02/combined_et_s42 | n03/factor_attention_h4_s137 |
| Headline | 24 | n04/factor_ssm_h4_s137 | m01/quarterly_ridge10 | m01/quarterly_ridge10 |
Mature label counts unchanged: 2428 preassessment including148 gap; per target h1/3/6/12/24 251/249/246/240/228;598 outcome-free assessment keys per target68/66/63/57/45. C028 assessment already exposed; not fresh holdout. All scores development-only.
Source blobs:
- n01 MLP11615c2a210664f8e94f36c20e0aff71915b9fef, driver5155a0aa12042b1e9be96762bdc6d86436e7cdbf.
- n02 recurrent e9b5139172fd734eb1654312f220272741c7661e, driver2e5a8c15d0bca1df26cbb2dee0d9113724257e56.
- n03 temporal2cc1c3e9aadbe627fd90932354a8ae5ad5446db7, driver43a5f0a13c37b866b1872dcd69d368bb66be364f.
- n04 forecast_blocks27b486bc7d3d2c6b042a4665716c48a541dae117, drivercb2d2621694f23dcd53ffa17161aaf21d0562ef3.
- Shared PCA ae1bcd49d595f7d63e380d5b2058eb9b02e91aef, regularized a491f59ee79c838f201aab424276bf72f4177d2b.
Tournament exact local/remote script blob170a9b85c5bf3c6f3fc794f1394e98f7447cec7a, results/C033/m05/EVIDENCE.sha256 and M05-local.sha256 identical blob68cb3a04b024acebab971a65089611884450c4c7.
