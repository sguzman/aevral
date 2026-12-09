# C026 final — NOAA forecast integration

Closed 2026-12-09 UTC. Authorized scope: compare archived forward NOAA temperature forecasts and incremental prior-only corrections on exact matched station targets; no market, deployment, paid data, or architecture sweep.

## Final assessment (Jan–Oct 2026)

Equal-city mean absolute error (MAE) in Celsius, with identical target keys within each track. All 28 correction models fitted once on May 2021–2024 training, evaluated in 2025 development, and frozen for 2026. Station-only controls are the exact C025 incumbent/A and ridge/A trained through 2023, not the latest full-history Aevral models. Regional ridge/C has 2025-only aligned coverage.

| Track | Model | 2025 MAE | 2026 MAE | 2026 RMSE | 2026 bias |
|---|---|---:|---:|---:|---:|
| Raw | incumbent | 1.752281 | 1.891090 | 2.554333 | 0.293644 |
| Raw | HRRR direct | 1.393721 | 1.403802 | 1.817679 | -0.345571 |
| Raw | HRRR ridge correction | 1.189201 | 1.188091 | 1.607851 | 0.281009 |
| Raw | GFS direct | 1.324989 | 1.374945 | 1.850826 | -0.075572 |
| Raw | GFS ridge correction | 1.158291 | 1.217446 | 1.668473 | 0.303591 |
| Raw | 50/50 HRRR/GFS | 1.180740 | 1.204241 | 1.590732 | -0.210572 |
| Raw | 50/50 HRRR/GFS + ridge | 1.065397 | 1.069181 | 1.460932 | 0.302959 |
| Hourly | incumbent | 1.828853 | 1.896067 | 2.678419 | -0.103083 |
| Hourly | LAMP direct | 1.040694 | 1.105662 | 1.505034 | 0.495398 |
| Hourly | LAMP + ridge | 1.015065 | 1.066646 | 1.435802 | 0.266542 |
| Native | incumbent | 1.827635 | 1.896196 | 2.681724 | -0.109377 |
| Native | LAMP direct | 1.034950 | 1.107347 | 1.506502 | 0.485545 |
| Native | NBM direct | 0.922486 | 1.038257 | 1.424742 | 0.041402 |
| Native | NBM + ridge | 0.938840 | 1.051798 | 1.424320 | 0.050450 |
| Native | 50/50 LAMP/NBM | 0.931792 | 0.998862 | 1.366369 | 0.263473 |
| Native | 50/50 LAMP/NBM + ridge | 0.937819 | 1.003596 | 1.370403 | 0.273386 |

All candidates, including bias-only, persistence, daily persistence and station ridge, appear in permanent metrics. Best observed MAE on each track is descriptive, not a new model selection or promotion: raw corrected blend, hourly corrected LAMP, native uncorrected blend. Relative to matched incumbent: 43.46%, 43.74%, 47.32% lower MAE respectively. Do not compare absolute MAE across tracks as if identical cohorts.

| Paired difference (original minus corrected, or stated baseline minus comparison) | 2026 delta C | nominal 95% interval C |
|---|---:|---:|
| HRRR direct - HRRR ridge | +0.215711 | [0.101035, 0.338377] |
| GFS direct - GFS ridge | +0.157499 | [0.047054, 0.271993] |
| Raw mean direct - mean ridge | +0.135060 | [0.035739, 0.240061] |
| Hourly LAMP direct - LAMP ridge | +0.039017 | [0.024106, 0.055899] |
| Native LAMP direct - LAMP ridge | -0.030013 | [-0.049264, -0.006096] |
| Native NBM direct - NBM ridge | -0.013541 | [-0.025050, -0.002587] |
| Native mean direct - mean ridge | -0.004734 | [-0.015974, 0.008920] |
| Native NBM direct - native mean direct | +0.039395 | [0.005330, 0.068579] |
| Raw incumbent - corrected mean | +0.821909 | [0.552958, 1.123996] |
| Hourly incumbent - corrected LAMP | +0.829422 | [0.731503, 0.933213] |
| Native incumbent - uncorrected mean | +0.897334 | [0.794626, 1.008416] |

Raw and hourly residual improvement replicated direction from development; native ridge correction does not improve NBM MAE, despite slightly lower RMSE. Uncorrected LAMP/NBM blend beats NBM MAE on 2026 native paired keys but not 2025. Native blend ridge difference inconclusive. Intervals use 2000 seed42 shared Monday-start UTC origin-week block resamples (28 nonempty raw weeks, 44 dense weeks); no multiplicity adjustment, no extrapolation from sparse sampled days. Bias is prediction minus observation. Dense hourly corrected LAMP is a promising complementary predictor; no deployment authorization or selection from assessment.

## Coverage and evidence
Raw 361 origins (243/64/54 train/dev/assessment), hourly 49,183 (20,587/15,686/12,910), native 87,552 (58,920/15,710/12,922). Assessment target counts 1,296 raw, 309,840 hourly, 103,364 native, total 414,500 overlapping track targets. Raw corrected mean KSEA/KORD 1.074952/1.063409, hourly corrected LAMP 0.956081/1.177210, native direct mean 0.906616/1.091109. All site/lead/month metrics and 177 paired intervals permanently in results/C026/f05-final; SHA256 manifest verified in successful run 48213362992. F03 independent audit 48205088549 verified 503,656 track keys, 2,772,664 predictions, 57 nonregional metric records; secondary regional metrics not independently reconstructed. F04 run 48210959635 journaled 28 fits; replay 48211542129 checked 758,040 NOAA rows, 1,516,080 corrections and 42 metrics. F05 run 48212731260 inference and 48213362992 exact source-join hash verification and independent correction replay: PASS 414,500 matched targets, 623,820 NOAA rows, 1,247,640 corrections, 177 paired intervals, zero fits. Permanent coefficients, fit journals, input fingerprints, data and cohort manifests, score tables and artifact registries under results/C026; full prediction artifacts expire March 2027, not permanently retained in Git.

Sources: NOAA HRRR/GFS via dynamical.org pinned archive (NOAA NWS NCEP/Open Data Dissemination, CC BY 4.0); IEM archived LAV/NBS station products. Existing exact C024 station sources restored by fingerprint. No interpolation; nominal six-hour minimum forecast initialization lag, not certified historical release availability. Two sites only; 2026 held out within C026, previously exposed elsewhere; no globally unseen or operational claim. Native NBM leads not dense hourly; raw sparse 10-day rotating cycles not representative of all hours. Training data coverage varies by product vintage. No aligned 2026 regional control or latest P13/C024 model comparison.

## Budget and disposition
28/32 successful new fits, no assessment fits or refits, four unused. The pre-score recipe lock allocated 28 corrections and four reserve slots rather than the roadmap's provisional eight assessment slots; assessment used zero fits. Metered source ingress 2,048,748,682 bytes (~1.91 GiB) under 4 GiB; prior unmetered body 3,948,770 bytes separately reported, actual earlier IP overhead unknown. No paid data or permission requests. Optional GEFS/spatial forecast extensions not pursued within this bounded campaign; no new work authorized. Earlier pre-fit compile and workflow parse failures repaired; no fit budget consumed by them. No pending human QA. Stop C026.
