# C060 — Sampled vertical forecasting experiment

Status: approved sampled pilot complete. No live forecasting or deployment.

## Results

All models use identical complete origins at KSEA and KORD. Train 2023 (85 origins/site), choose alpha on 2024 (83), assess frozen models on 2025 (60). Every origin has 24 hourly targets. 2025 is an exposed retrospective period and covers January–August only.

| Model | 2024 development MAE °C | 2025 MAE °C | 2025 RMSE °C | 2025 bias °C |
|---|---:|---:|---:|---:|
| A station history | 2.2813 | 2.1636 | 2.9829 | +0.3842 |
| B A + surface forecast | 2.2396 | 2.1163 | 2.8801 | +0.3396 |
| C A + vertical column | 2.1319 | 2.1649 | 2.9281 | +0.1175 |
| D B + vertical column | 2.1277 | 2.1660 | 2.9323 | +0.1410 |
| Persistence | — | 3.7728 | 4.9978 | −2.9898 |
| Seasonal daily climatology | — | 3.4425 | 4.5018 | +0.4775 |

All four recipes selected alpha 1 from 1, 10, 100 on 2024. The 2024 vertical improvement did not persist in aggregate MAE on 2025. B had lowest assessment MAE and RMSE. C and D reduced warm bias relative to A and B respectively.

| Paired MAE contrast °C | Difference | 95% month-block interval |
|---|---:|---:|
| B−A | −0.0472 | [−0.1004, +0.0061] |
| C−A | +0.0014 | [−0.1200, +0.1235] |
| D−B | +0.0496 | [−0.1131, +0.1934] |
| D−C | +0.0010 | [−0.0067, +0.0123] |
| D−A | +0.0024 | [−0.1217, +0.1258] |

Negative favors the first model. Intervals use 2,000 paired month-block draws, seed 42, eight blocks, without multiplicity adjustment. They are descriptive and imprecise. B vs A improves Chicago MAE from 2.9420 to 2.8342°C and worsens Seattle from 1.3852 to 1.3985°C. See [full metrics](../../results/C060/assessment/metrics.json) for site, lead and seasonal breakdowns.

## Verification and resources

[Corpus run](https://github.com/sguzman/aevral/actions/runs/53289168845) passed all 36 shards / 288 cycles, 4,800,843,771 accepted ingress bytes, zero quota drops. [Manifest](../../results/C060/corpus/manifest.json). Station preparation and failed initial probes were separately accounted for in [coverage](S02-coverage.md). NOAA Global Hourly AWS FM-15 temperature quality 1/5 replaced rate-limited IEM; exact parity with earlier IEM targets is unverified. [Coverage audit](../../results/C060/stations-final/coverage-audit.json).

[Selection](https://github.com/sguzman/aevral/actions/runs/53299024419) froze train-only models before [assessment](https://github.com/sguzman/aevral/actions/runs/53299644793). [Independent replay](https://github.com/sguzman/aevral/actions/runs/53300110961) checked eight selected site models, six metric sets, five contrasts and normal-equation residuals (max relative 3.18e−16). [Audit](../../results/C060/assessment/audit.json) · [Frozen models](../../results/C060/model/frozen.json).

Each 00 UTC HRRR +6 h forecast was used at a nominal 12 UTC origin. Fields include 2m temperature, surface pressure, and temperature, humidity, grid-relative wind and height at 925/850/700/500 hPa. Pressure masks use surface pressure. 5×5 patches are retained, but C/D use the center column only. The surface control also uses the 5×5 mean. Original forecast publication times remain uncertified.

## Disposition

The experiment found no reliable aggregate MAE improvement from the center column over the surface control. It cannot establish the value of spatially varying upper-air cells, a full-field forecast or operational performance. Sampling is sparse, sites are limited, and 2025 autumn/winter coverage is incomplete. No further fits or acquisition authorized by this pilot.

A possible next separate experiment would compare fixed horizontal summaries at each pressure level against D using the already saved patches. Freeze features on training data, treat reused 2025 as exploratory, and seek a genuinely later assessment period for confirmation. Avoid expensive volumetric neural training until that increment is measured.
