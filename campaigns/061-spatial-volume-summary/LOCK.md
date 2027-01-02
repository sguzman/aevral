# C061 — Spatial volume summaries

User approved testing neighboring atmospheric cells using the C060 corpus. No new weather acquisition or neural training.

## Fixed design

Reuse the exact C060 station identities, origin eligibility, 2023 training, 2024 development and 2025 January–August retrospective assessment. C060 results and 2025 are already exposed. All new 2025 comparisons are exploratory. Retain frozen C060 B (surface) and D (surface plus center column) unchanged.

E extends D with three spatial features per field and pressure level: 5×5 patch mean minus center, centered grid-x difference and centered grid-y difference. Use TMP/RH/UGRD/VGRD/HGT at 925/850/700/500 hPa. Mask cells where pressure exceeds matching surface pressure. A mean needs at least 8 valid noncenter neighbors. Each gradient needs both opposing cells and center above ground. Add valid fraction and x/y availability per level. Preserve grid-relative axes and winds. No geographic advection claim. Missing values imputed from training only with explicit availability features.

Fit per-site, 24-output ridge on 2023. Choose E alpha from 10, 100, 1000, 10000 using equal-site 2024 MAE, ties toward larger alpha. No changes after assessment. Freeze coefficients, transforms and input fingerprints before reading 2025 outcomes for scoring. Report E−D and E−B, MAE/RMSE/bias by site, lead and season, and paired month-block 95% intervals using 2,000 draws seed 42. Audit normal equations and metrics. Record all candidate outcomes.

## Limits

Eight candidate site fits, no additional source requests, no GPU. C060 source and timestamp limitations carry forward. This tests summaries of a small 3D volume, not full-field forecasting. A fresh prospective period is required for confirmation.
