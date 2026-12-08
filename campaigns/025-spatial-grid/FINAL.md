# C025 final — spatial atmospheric context
Closed 2026-12-08. Purpose: measure information increment rather than hunt architectures. No operational/deployment/market claims.

## Outcome
Matched 2021–23 training, 2024 development, 2025 frozen assessment; 2 anchors KSEA/KORD; 6 lagged HRRR analysis fields, 4 lag slots, native 3 km 25×25 patch. Station-only, center-cell, handcrafted regional, flat patch, per-lag spatial CNN, separable space-time CNN, original SGD incumbent. All 20 successful model fits audited; assessment no retraining. The original incumbent in C025 is reconstructed on the shorter fixed history, not the previous full-history C024 model. No exactly aligned P13/E08/stack predictions established, no claim of outperforming them.

| Recipe | 2024 equal-city | 2025 equal-city | KSEA 2025 | KORD 2025 |
|---|---:|---:|---:|---:|
| incumbent/A | 1.824491091 | 1.829708452 | 1.394352637 | 2.265064267 |
| ridge/C | 1.853556572 | 1.832211252 | 1.471188323 | 2.193234180 |
| ridge/B | 1.866116431 | 1.856738359 | 1.509997084 | 2.203479634 |
| ridge/A | 1.907173279 | 1.890092258 | 1.530419509 | 2.249765006 |
| mlp/A | 2.077084334 | 2.125208268 | 1.633975610 | 2.616440926 |
| mlp/B | 2.136064102 | 2.145238857 | 1.644222158 | 2.646255556 |
| encoder/temporal | 2.127019486 | 2.185412461 | 1.612210599 | 2.758614323 |
| encoder/spatial | 2.231278803 | 2.228027236 | 1.663651211 | 2.792403261 |
| mlp/C | 2.303712638 | 2.286171867 | 1.720007337 | 2.852336397 |
| encoder/flat | 2.752949803 | 2.874413250 | 2.258893810 | 3.489932690 |

MAE in degrees Celsius, equal weight per city then per origin/lead. Primary assessment ridge A→B −0.033353899 [−0.048792795,−0.018539048]; B→C −0.024527107 [−0.034967159,−0.014917222]; A→C −0.057881006 [−0.077620109,−0.038803579], ~3.06% reduction. Replicates development A→C −0.053616707 [−0.07896726,−0.02719847], ~2.81%. Hence both external center information and spatial context contribute within ridge. Regional vs original incumbent +0.002502800 [−0.045504467,+0.045811246], inconclusive overall. KSEA +0.076835687 [0.032244093,0.117432222], KORD −0.071830086 [−0.144604927,−0.004216289]. MLP regional vs A +0.160963599 [0.071611197,0.240275066], deteriorates. Temporal encoder vs flat −0.689000789 [−0.761111884,−0.621963677], but temporal vs spatial −0.042614775 [−0.088306477,0.003129221] inconclusive in assessment despite development improvement. Temporal vs incumbent +0.355704009 [0.295811040,0.416692528]. No overall incumbent displacement. Single seed, two sites, unadjusted paired 7-day UTC block percentile 95% intervals 2000 seed42, no familywise adjustment, 2025 held out within C025 but not necessarily globally unseen.

## Data and verification
S00 metadata / pinned snapshot YBMX9CKDV6H1J1J40JG0; S01 pilot verified; S02 252 cubes, 329040000 finite values, 43872 frames per site; exact cohort KSEA 23139/7730/7998 and KORD 24496/8177/7712. Common support 100% of station-eligible rows; absolute 2025 coverage 91.54%/88.27%. Nominal analysis lags 6/12/24/48h, not certified historical availability. Assimilated analysis is not independent raw observation; no future-analysis input. Source NOAA NWS NCEP HRRR data processed by dynamical.org from NOAA Open Data Dissemination archives, CC BY 4.0.
S03 development audit 48096521844; S04 encoder audit 48138205385; supplemental original incumbent audit 48145061996. Frozen replay 48148829305 reproduced all 3817680 predictions with max difference 1.01963e-12 C; assessment 48150267258 produced 3770400 forecasts; final independent audit 48151593992 and Rust 48151594302 passed, durable commit a2f0e7d. Exact target parity, keys, per-lead/month/season metrics and paired intervals verified. Permanent evidence in results/C025/s02/audit, s02/cohort, s03/development-audit, s04/development-audit, s04/incumbent-audit, s04/replay.csv, s04/assessment-audit and artifact registries. Bulk source/model/prediction artifacts have registered expiration in March 2027; not permanently retained in Git. Reconstruct only from pinned sources subject to authorized budget.

## Budget and disposition
20/48 successful fits (12 S03, 6 S04, 2 original incumbent); zero assessment fits; 28 unused; peak training RSS 314476 KiB, assessment 85988 KiB, two workers. 1923073341 accepted IP bytes acquisition including pilot (zero quota drops), 2371893955 bytes remaining under 4 GiB cap. No extra field downloads since S02. S05 forecast vintage/payload gate not demonstrated, blocked conditional track; free sources exist, no proof of impossibility, see S05.md. 2026 and probability/extrema deferred, no frozen calibration recipe, no further fits. No paid data, trading, GPU, or deployment. Stop approved scope. Architecture decisions, nominal lag, two sites, exact cohort, budget, and no-refit assessment are documented design choices; limitations explicit.

Recommendation for a separately authorized future campaign: treat regional ridge as a complementary predictor, not a replacement. Investigate genuinely archived forward HRRR forecasts and incremental spatial forecast context only with a prospective vintage and coverage/transfer lock; no post-hoc 2025 blend selection. No new work authorized by this recommendation.
