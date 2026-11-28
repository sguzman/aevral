# C020 — Decision to park multiresolution representation

**Research direction parked by user decision on 2026-11-28.** This is a stopping decision for the specific tested representation, not a completed final campaign report.

At the decision checkpoint, 11 of 20 station-year groups (55 of 100 planned fits) had completed successfully. 35 fits in seven groups independently passed; four new groups (20 fits) are submitted for independent audit. Four groups running and five queued in the existing bounded CI run. The connected GitHub interface has no cancellation action, so the already authorized run may finish. Do not initiate new training, repeat successful fits, or expand this approach. Archive the remaining original results and independent audit evidence as available.

## Interim results

Pooled MAE in degrees Celsius. V = independently verified group, P = producer result pending independent audit. Original and wider control use only 72h history; MR recipes add progressively coarser blocks (see [frozen manifest](manifest.md)).

| Station | Year | Base80 | Wide control | MR14 | MR91 | MR364 | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| PHNL | 2024 | 0.674230 | 0.674824 | 0.706644 | 0.825544 | 0.956128 | V |
| PHNL | 2025 | 0.687157 | 0.691144 | 0.707244 | 0.760706 | 0.927448 | V |
| KSAN | 2024 | 0.919787 | 0.920349 | 0.931460 | 1.042885 | 1.217183 | V |
| KSAN | 2025 | 0.983279 | 0.982398 | 1.017309 | 1.081932 | 1.443559 | V |
| LPMA | 2024 | 0.830365 | 0.830664 | 0.859972 | 0.944929 | 1.251319 | V |
| LPMA | 2025 | 0.768806 | 0.770240 | 0.791730 | 0.880683 | 0.926378 | V |
| WSSS | 2024 | 0.951832 | 0.953787 | 1.001792 | 1.078395 | 1.231097 | V |
| WSSS | 2025 | 0.979522 | 0.978463 | 1.025449 | 1.136495 | 1.298555 | P |
| KPHX | 2024 | 1.271711 | 1.279131 | 1.308820 | 1.425008 | 1.601545 | P |
| KPHX | 2025 | 1.235824 | 1.248398 | 1.268894 | 1.328250 | 1.786938 | P |
| SEQM | 2024 | 1.224927 | 1.223330 | 1.246757 | 1.339580 | 1.537260 | P |

All 33 completed MR comparisons are worse than base80; no exceptions among the first 11 groups. Equal-station-year mean relative MAE change: wide control 0.22%, MR14 +3.30%, MR91 +13.01%, MR364 +35.00%. Interim descriptive summary, not a significance claim or completed 20-group average. Wider control is close to base80; added historical features or fixed optimization/representation interactions are plausible contributors. Calendar features already encode seasonal phase. The experiment does not isolate mechanism, rule out alternative multiresolution architectures, or show that older weather information is intrinsically useless.

## Disposition

Keep C019 Honolulu P13 0.668764°C as the current lowest observed benchmark. Do not tune this representation or add an ensemble variant. The original historical folds are exposed; no new prospective confirmation. No new campaign selected or authorized by this stop decision.

[Original training run](https://github.com/sguzman/aevral/actions/runs/46167667680) · [Verified evidence](../../results/C020/verified/) · [Frozen cohorts](../../results/C020/cohort/cohorts.csv). Bulk artifacts have 90-day retention. Preserve full numerical archive and source fingerprints before final closure.
