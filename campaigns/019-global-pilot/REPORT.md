# C019 — Global temperature predictability pilot

**Completed 2026-11-28.** Twelve stations acquired and audited, eight local MLPs and three preselected P13 ensembles trained, all eleven independently verified. No additional architectures, tuning, seeds or stations introduced.

## Findings

Honolulu P13 achieved **0.668764°C pooled MAE** on 199,344 target occurrences (8,306 origins), the lowest observed among Aevral's tested station/model combinations. Its lead-24 MAE was 0.747591°C. Funchal MLP achieved 0.768806°C. Both remain lowest among MLPs when synchronized on common UTC origins. All eleven models beat daily persistence; all three P13 ensembles improved on their paired MLP. This is historical screening, not a globally optimal or prospectively confirmed result.

The Honolulu P13 error is approximately 27.17% below the historical LAX P13 reference (0.918251°C); training periods and stations differ, so this is descriptive rather than a matched comparison.

## Frozen protocol and eligibility

[Manifest](manifest.md) · [Station registry](stations.csv) · [Cohort lock and immutable source inventory](cohort-lock.csv) · [Continuity review](continuity.md).

IEM routine METAR/ASOS series, completed UTC hourly bins, 2015–2024 training, 2025 assessment, prior-only P13 annual calibration 2022–2024. Fixed 72 hourly temperatures and eight calendar/weather inputs, seed 42. All 24 targets and causal history required; missing or conflicting data excluded, no imputation. Eligibility selected before fitting. Training-only month/hour climatology, last-value and daily persistence baselines.

| Station | ICAO | Training origins | Assessment origins | Decision |
|---|---|---:|---:|---|
| San Diego | KSAN | 81088 | 7639 | MLP |
| Honolulu | PHNL | 79882 | 8306 | MLP + P13 |
| Lima–Callao | SPJC | 67050 | 8167 | Excluded: unresolved continuity |
| Arica | SCAR | 23318 | 2111 | Excluded: insufficient coverage |
| Funchal | LPMA | 73129 | 7730 | MLP |
| Singapore | WSSS | 61714 | 7652 | MLP |
| Malé | VRMM | 8450 | 2309 | Excluded: insufficient coverage |
| Mombasa | HKMO | 3041 | 1045 | Excluded: insufficient coverage |
| Phoenix | KPHX | 74015 | 7612 | MLP + P13 |
| Quito | SEQM | 44213 | 6720 | MLP |
| Chicago | KORD | 79321 | 7712 | MLP + P13 |
| Auckland | NZAA | 66617 | 8641 | MLP |

Possible origins: 87,576 training and 8,737 assessment. Nine passed numerical gates; Lima excluded conservatively due to unresolved observing-site continuity through airport transition. No coastal-desert ensemble slot filled. Chicago documented compatible within-airport relocation, Honolulu primary DCP metadata update, Singapore two historical records with uncertain exact sensor attribution. No merged aliases or fallback data. [Full annual/quarter coverage, source fingerprints and conflicts](../../results/C019/coverage/) · [Probe evidence](../../results/C019/probe/) · [NOAA station histories](../../results/C019/history/).

## Verified point results

Pooled scores over all 24 leads; Celsius. Skill is 1 − model MAE / daily persistence MAE. Each model uses its station's locked matched cohort.

| Station | Model | Targets | MAE | RMSE | Lead 24 MAE | Daily MAE | Daily skill |
|---|---|---:|---:|---:|---:|---:|---:|
| Honolulu | P13 | 199344 | 0.668764 | 0.921993 | 0.747591 | 0.871775 | 23.29% |
| Honolulu | MLP | 199344 | 0.687157 | 0.941763 | 0.764714 | 0.871775 | 21.18% |
| Funchal | MLP | 185520 | 0.768806 | 1.006725 | 0.839129 | 0.963497 | 20.21% |
| Singapore | MLP | 183648 | 0.979522 | 1.355652 | 1.101547 | 1.278173 | 23.37% |
| San Diego | MLP | 183336 | 0.983279 | 1.400652 | 1.150342 | 1.243911 | 20.95% |
| Auckland | MLP | 207384 | 1.139926 | 1.484985 | 1.403767 | 1.581279 | 27.91% |
| Quito | MLP | 161280 | 1.150394 | 1.539546 | 1.249845 | 1.444358 | 20.35% |
| Phoenix | P13 | 182688 | 1.211063 | 1.759010 | 1.511880 | 1.841616 | 34.24% |
| Phoenix | MLP | 182688 | 1.235824 | 1.764791 | 1.530983 | 1.841616 | 32.89% |
| Chicago | P13 | 185088 | 2.008695 | 2.798197 | 2.787062 | 3.444611 | 41.69% |
| Chicago | MLP | 185088 | 2.138597 | 2.912954 | 2.854800 | 3.444611 | 37.91% |

Full precision, all 24 leads, persistence, daily persistence, climatology, and quarter metrics with individual denominators: [MLP numerical evidence](../../results/C019/assessment/mlp/) and [P13 numerical evidence](../../results/C019/assessment/p13/). Quarter metrics group individual target UTC hours, including origins crossing quarter boundaries; coverage gate instead counts quarter-contained windows. Overlapping targets and paired models are not independent observations.

## Probabilistic results

CRPS in Celsius. Central interval empirical coverage / average width (°C). Each P13 uses 99 ordered supports. Independently recomputed scores.

| Station | CRPS | 50% coverage / width | 80% coverage / width | 90% coverage / width | 95% coverage / width |
|---|---:|---:|---:|---:|---:|
| Honolulu | 0.488281 | 48.34% / 0.999 | 79.96% / 2.133 | 90.64% / 2.999 | 94.82% / 3.700 |
| Phoenix | 0.888559 | 52.74% / 1.936 | 82.36% / 3.930 | 91.75% / 5.552 | 95.53% / 6.959 |
| Chicago | 1.458141 | 51.84% / 3.270 | 81.56% / 6.633 | 91.29% / 9.101 | 95.13% / 11.016 |

P13 MAE reduction relative to MLP: Honolulu 2.68%, Phoenix 2.00%, Chicago 6.07%.

## Synchronized origins and measurement resolution

All eight MLPs share 3,482 UTC forecast origins (83,568 target occurrences per station). Same UTC hours need not imply same local solar times.

| Station | Own MLP MAE | Common MLP MAE | Common daily skill | Integer-C target occurrences / own targets |
|---|---:|---:|---:|---:|
| Honolulu | .687157 | .656173 | 21.86% | 29596 / 199344 |
| Funchal | .768806 | .763577 | 19.49% | 185520 / 185520 |
| San Diego | .983279 | .883360 | 20.25% | 20213 / 183336 |
| Singapore | .979522 | .983286 | 24.63% | 183648 / 183648 |
| Auckland | 1.139926 | 1.143548 | 27.98% | 207384 / 207384 |
| Quito | 1.150394 | 1.162895 | 20.53% | 161280 / 161280 |
| Phoenix | 1.235824 | 1.225581 | 34.54% | 20775 / 182688 |
| Chicago | 2.138597 | 2.170805 | 34.02% | 21336 / 185088 |

LPMA, WSSS, SEQM and NZAA targets all lie on an integer-C grid. US stations exhibit different values after source Fahrenheit conversion; exact tenth-C counts equal integer-C counts in these exports. These are recorded quantization properties, not physical instrument accuracy or intrinsic forecast error floors. Common-origin comparison is MLP-only; within-site MLP/P13 comparisons use identical full matched cohorts. [Exact synchronized results](../../results/C019/assessment/synchronized/metrics.csv).

## Reproduction and integrity

[All eleven training jobs](https://github.com/sguzman/aevral/actions/runs/46162936514) · [Independent MLP verification](https://github.com/sguzman/aevral/actions/runs/46163329852) · [Honolulu P13 verification](https://github.com/sguzman/aevral/actions/runs/46164139364) · [Phoenix/Chicago P13 verification](https://github.com/sguzman/aevral/actions/runs/46164468584) · [Synchronized verification](https://github.com/sguzman/aevral/actions/runs/46163784496).

[Independent auditor](audit.rs) reconstructs raw UTC bins, conflicts, matched origins, targets, baselines, climatology and every pooled/lead/quarter score and probabilistic support metric without importing producer code. This verifies scores, not independent retraining of weights. Exact training commit 8ecb4491d915fe084992e7b18f9beeaa853aee9a; locked Rust/Nix recipes. Bulk original raw data, model artifacts and prediction/support CSVs are retained in Actions artifacts for 90 days; Git preserves IDs, digests, source and output hashes, metrics and fit logs. Byte-exact reproduction after expiry requires external retention of original bulk artifacts.

While artifacts remain available, retrieve snapshot ID from cohort-lock.csv, verify ZIP and internal hashes, then run cargo build --locked --release and target/release/aevral global-assessment SNAPSHOT ICAO OUTPUT mlp. For P13, use nix develop .#boosting --no-update-lock-file --command for build and invocation, recipe p13. Source hashes and frozen permissions enforced in CLI. Earlier probe identifier errors (Honolulu/Auckland), copied Lima checksum typo and missing empty directory in archival retry were corrected without changing valid observation data; final coverage and verification gates passed.

## Interpretation and stop condition

Low absolute error and relative skill answer different questions; Chicago is harder in absolute terms but improves substantially relative to daily persistence. The findings support further exploration of maritime sites but cannot establish causality, worldwide minimum, statistical significance or performance on unobserved years. Each site is a single operational airport observation series, not a citywide average. Fresh holdout required to confirm the selected Honolulu result. C018 prospective LAX forecast remains separate and unscored until full observations become available.

**C019 complete.** No extra fits, atlas expansion, macroeconomic research or multiresolution campaign authorized by this pilot. Await next campaign decision.
