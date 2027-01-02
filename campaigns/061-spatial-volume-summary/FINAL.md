# C061 — Spatial volume summaries

Completed and independently audited. No new weather data acquired.

## Results

E adds 5×5 patch mean-minus-center and centered grid-axis differences at each pressure level and field, plus availability flags. Its 105 features are fitted with ridge separately for each station and forecast lead. B is the frozen surface control; D adds only the center vertical column.

| Model | 2025 MAE °C | RMSE °C | Bias °C |
|---|---:|---:|---:|
| B surface | 2.1163 | 2.8801 | +0.3396 |
| D surface + column | 2.1660 | 2.9323 | +0.1410 |
| E surface + column + spatial summaries | 2.5280 | 3.3449 | +0.2129 |

E−B = +0.4117°C, 95% paired month-block interval [+0.1725,+0.6348]. E−D = +0.3621°C [+0.1267,+0.6448]. Positive means E was worse. Both sites deteriorated. Seattle E 1.7990 vs B 1.3985°C; Chicago E 3.2570 vs B 2.8342°C.

2024 selection MAE for alpha 10/100/1000/10000 was 2.7325/2.6396/4.2228/6.6418°C. Alpha 100 was frozen before 2025 assessment. The 2024 B and D development MAEs were 2.2396 and 2.1277°C. No post-assessment tuning.

## Interpretation

This fixed set of spatial summaries did not improve temperature MAE. The model had 105 features and only 85 training origins per site, so estimation variance is a plausible explanation. The experiment does not isolate that cause. It does not rule out other spatial representations, larger cohorts, other targets, or physically constrained models.

The 2025 assessment reuses exposed January–August observations (60 origins per site). Intervals use eight month blocks, 2,000 draws and seed 42. The evidence is exploratory, with no fresh prospective confirmation. C060 source, station QC and historical publication limitations apply.

## Evidence

[Selection](https://github.com/sguzman/aevral/actions/runs/53301527058) froze coefficients and transforms. [Assessment](https://github.com/sguzman/aevral/actions/runs/53302003695) scored unchanged models. [Independent numerical and metric audit](https://github.com/sguzman/aevral/actions/runs/53302517985) passed for both selected site models, three metric sets and two paired contrasts. Maximum relative normal-equation residual was 4.12e−16.

[Metrics](../../results/C061/metrics.json) · [Audit](../../results/C061/audit.json) · [Frozen model](../../results/C061/frozen.json) · [Feature and evaluation lock](LOCK.md)

## Disposition

The approved experiment is complete. No further fits or data acquisition are running. A possible separate experiment would predeclare a much smaller physically motivated feature set, such as lower-level temperature gradients and vertical wind shear, and evaluate it against B/D. A later prospective period would be needed for confirmation. This remains a proposal.
