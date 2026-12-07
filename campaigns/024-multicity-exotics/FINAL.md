# C024 — Multicity exotic forecasting: final retrospective report
2026-12-06 local / 2026-12-07 UTC. Bounded experiment program concluded; no deployment or market authorization.

## Main results
Eight core stations (KDEN, KLAX, KLGA, KMIA, KORD, KPHX, KSEA, PHNL), frozen 2025 and Jan–Oct 2026 cohorts, 1,494,552 and 1,209,720 paired hourly target/forecast rows per complete recipe. 2024 development alone determined promotions. 2025 was used for chronological 2026 calibration only, not recipe selection. Earlier historical exposure (especially KSEA) precludes a pristine prospective-test claim.

| Recipe | 2025 equal-city MAE °C | 2026 equal-city MAE °C |
|---|---:|---:|
| Lead-specific convex stack | 1.426783 | 1.490300 |
| Global convex stack | 1.428022 | 1.491110 |
| E08 + ModernTCN | 1.429018 | 1.492346 |
| E08 + TSMixer | 1.430751 | 1.494879 |
| E08 | 1.433892 | 1.500142 |
| P13 median | 1.436470 | 1.493357 |
| Incumbent | 1.479989 | 1.547485 |
| ModernTCN C | 1.562620 | 1.633005 |
| TSMixer B | 1.565697 | 1.638132 |
| PatchTST C | 1.603671 | 1.712702 |
| Mamba C | 1.647026 | 1.761193 |
| S4D C | 1.693536 | 1.772325 |
| TimeMixer C | 1.679172 | 1.785253 |
| Daily | 2.286613 | 2.354711 |
| Persistence | 3.447410 | 3.498318 |

Seed42 primary, not a post-hoc promotion. Seed123 sensitivity ModernTCN 1.560494/1.607075, TSMixer 1.575876/1.605545; rank can change with seed. 2025 ridge-B/C 1.600741/1.632092; 2026 ridge controls blocked. Dense B/C and all other recipes in full summary. Compare candidate vs matching B/C control for architecture-at-budget, not causal cross-track claims.

Lead stack mean city-relative improvement vs P13 0.6233% / 0.3303%; vs E08 0.5014% / 0.5679%. Conditional 7/14/28-day bootstrap intervals exclude parity vs P13 in 2025 but cross parity in 2026. Six combinations (four stacks and ModernTCN/TSMixer additions) improve vs E08 with intervals excluding parity at all three widths in both years. No multiplicity correction, no prospective significance claim. TimeMixer addition consistently degrades. Full point summary and paired uncertainty in results/C024/p09/point and evidence; lead and season/city tables in P03/P07 detail. All 336 individual and 192 ensemble outcomes independently scored. 900 additional bootstrap rows, 4096/4096 valid each, plus earlier 144 ensemble bootstrap rows.

## Probability and rolling extrema
P13 marginal replay: 400 groups, 8800 scores, all 16 station-years independently verified within 1e-9. Point-only stacks are not calibrated marginal distributions. P08 uses 99 paths, exact P13 marginals or preselected E08+TSMixer shift; 128 outcomes. Historical residual shuffle with original P13 reduces min CRPS 1.379826→0.878276 (2025), 1.506872→0.919046 (2026); max CRPS 1.514992→1.098535 and 1.460306→1.119380. 2026 nominal 80% min coverage 42.12%→80.18%, max 51.40%→75.04%. Analog and historical generally beat Gaussian; dependence matters more than the small center shift. Independent full replay verified 30,648,416 per-origin score values, maximum discrepancy reported rounded 1e-12, exact bitwise marginal preservation; rank primitives and input adapter shared. Not calendar-day settlement, not a comparison with a dedicated extrema model, no trading performance.

## Negative and blocked findings
- P00 historical parity KSEA/PHNL passed; source and feature gates closed. P01 causal API and independent scorer tested.
- P02 18 compact native recipes across nine families, 36 candidate +14 control fits, four no-fit outputs. Promotions MC-C, PT-C, MB-C, SD-C, MM-C, TM-B; TimesNet/iTransformer/FITS not promoted. Native adaptations, not claims of official architecture equivalence.
- P03 186 development fits +26 reuses, 304 canonical assessment fits +32 no-fit outcomes, 16 2026 ridge cells blocked; climatology separately fitted comparator blocked. Exact cohort and target alignment verified.
- P04 spatial graph: all four KSEA/KORD 2024/25 synchronized cohorts fail locked 40k train/70% evaluation coverage; zero fits; no graph accuracy claim. 130/216 annual acquisition requests.
- P05 frozen foundation checkpoints: both synthetic parity passed; Chronos 30/32 eligible historical outcomes (two coverage blocked), TimesFM 32 blocked by upstream byte cap. Chronos 72h/168h equal-city relative MAE penalties vs E08 29.04%/19.93% (2025), 27.48%/19.90% (2026); 30/30 beat persistence, 0/30 beat E08/P13/lead stack on their matched cohorts. Unknown pretraining overlap and unequal information/coverage; no comparative probability claim. 3,284,161,624/4,000,000,000 upstream bytes.
- P06 120 outcomes, 18 fits, local wins 57/60, zero-shot global wins 0/12. 2025 held-out global penalties MC +42.55%, PT +41.89%, dense +91.22%. Fixed 8192 total samples (1024/core city pooled), distinct scaling; no universal claim against larger/adapted global models.
- P07 192 combinations, P08 128 path outcomes, verified as above. P09 remaining marginal/point/uncertainty audits passed.

## Cost frontier
All 352 canonical assessment/bundle resource records measured. Sum recorded user+system CPU 15,744.14s = 4.3734 CPU-hours for these archives only; not total campaign compute. Other phases/duplicate runs/audits/compilation/acquisition not included; exhaustive total campaign CPU-hours unavailable in this ledger. 2026 seed42 TSMixer 25.68s, MC 31.35s, incumbent 51.65s, dense-C 250.54s mean per-city recorded wall time. Four-member E08/P13 serial summed member wall 141.75s, five-member MC addition 173.1025s, ten-member stack 401.18s; 2025 148.51125/180.24875/397.84375s. Shared entire ensemble bundle adds 0.92625s (2026), 1.14625s (2025), not per-recipe timings. Peak sequential RSS 306284 KiB 2026, not concurrent memory. Base execution includes training and assessment, not live inference. Calibration and development cost excluded from these frontier numbers; report as partial measured cost, not full lifecycle cost. 2026 lead stack 2.83x P13 member wall for small accuracy gain; ModernTCN addition intermediate. No automatic production promotion.

## Budget and integrity
Known successful fits: 2 P00 +50 P02 +186 development +304 canonical assessment +24 P07 +24 accidental duplicate batch04 +18 P06 +16 P08 =624/650. Shared pool 250/240, ten over cap; explicitly disclosed and continuation authorization recorded in P06.md, not retroactive compliance. Canonical recovery artifacts retained; no outcome-based duplicate selection. 41 audited failed prefit jobs, malformed P06 workflow zero jobs. No additional fits in P09. This is known execution accounting, not proof every unregistered job was searched.

## Evidence and reproducibility
Phase manifests P00–P09 and immutable matrices are canonical. See results/C024/p02/leaderboard.csv; results/C024/p03/assessment-batch01..06-audit; results/C024/p07/ensemble-{2025,2026}-{audit,detail}; results/C024/p05/chronos-audit; results/C024/p06/audit; results/C024/p08/audit and summary.csv; results/C024/p09/{point,evidence,cost}. Registry CSVs retain exact run, artifact ID, name and SHA256; bulk predictions/model weights remain in expiring Actions artifacts (typically 90 days), not permanent Git bytes. Compact metrics and manifests are permanent Git records. Reproduce using pinned revision, Cargo.lock/flake.lock and corresponding path-specific .github/workflows/c024-* workflow; obtain original archive via authenticated GitHub artifact API, check ZIP SHA and internal EVIDENCE.sha256 before use. For no-fit audits use cargo build --locked --release --bin c024_assessment_bootstrap / c024_probability_audit / c024_joint_replay and their documented CLI in source/workflow. Verify each evidence directory with sha256sum -c EVIDENCE.sha256; source-manifests.sha256 from repository root. Do not silently replace expired source bytes; mark unavailable or version separately. Final evidence run 47735326334, cost run 47736426340. Ensemble cost frontier separately committed 7f2234b. Source-level registry completeness and lifecycle CPU totals are limited; no assertion that all archived weights will remain accessible indefinitely.

## Conclusion
Empirical hourly accuracy leader: lead-specific ten-member stack, modest advantage over P13 and not conclusive in 2026. Strongest practical standalone exotic primary-seed candidate ModernTCN, TSMixer close. Largest observed probabilistic improvement: empirical temporal dependence for rolling extrema. Spatial graph blocked by coverage, foundation models and fixed-budget pooling did not beat strong local baselines. Stop C024; new grid/spatiotemporal campaign requires separate initiation. No live trading or deployment.
