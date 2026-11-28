# C018 — Los Angeles deployment and transfer assessment

**Historical assessment and live deployment complete.**

## Experimental contract

The protocol was frozen before LAX historical acquisition; no architecture search or tuning was performed. Routine UTC IEM LAX observations from 2000–2025 were acquired in 26 immutable annual files. The strict ingestion audit found zero conflicting timestamps. Assessment uses calendar 2025, complete 72-hour histories and 24-hour labels, exact causal origin weather, and strict target boundary rules. Training labels precede 2025; P13 calibration is annual out-of-fold 2022–2024 (24,211 origins). Local transforms are fitted on training only; Seattle transfer uses Seattle-fitted transforms. The matched assessment consists of 7,406 of 8,737 possible origins (84.76%), or 177,744 hourly targets; 7,790 origins had complete temperatures. See [frozen protocol](manifest.md) and [coverage](../../results/C018/coverage.csv).

## Independently verified results

| Model | MAE °C | RMSE °C |
|---|---:|---:|
| LAX P13 | 0.918250954153 | 1.312933297066 |
| LAX incumbent MLP | 0.945110265288 | 1.335534230228 |
| Daily persistence | 1.225245921727 | 1.757321040612 |
| KSEA incumbent MLP transferred to LAX | 1.810404327173 | 2.347878814381 |

P13 improves MAE by 2.84% relative to the local MLP and 25.06% relative to daily persistence. Transferring Seattle weights without local refitting performed worse than persistence. The same fixed P13 recipe beat the incumbent in both Seattle and Los Angeles; this does not imply superiority in every climate or against every possible competitor.

### Lead-specific P13 skill

| Lead (hours) | MAE °C |
|---|---:|
| 1 | 0.483598 |
| 6 | 0.828420 |
| 12 | 0.952937 |
| 18 | 1.036147 |
| 24 | 1.085903 |

### Probabilistic calibration

Pooled CRPS = 0.675024772682°C.

| Nominal coverage | Observed coverage | Mean width °C |
|---|---:|---:|
| 50% | 51.4262% | 1.413517 |
| 80% | 81.0812% | 2.937816 |
| 90% | 90.8621% | 4.117680 |
| 95% | 94.7672% | 5.113401 |

The independent auditor reconstructed all pooled and per-lead metrics, matched target and persistence values, ordered supports and medians, and CRPS using a separate gap formula. The assessment fitted, serialized and reloaded each evaluated model before inference. No significance test was specified for this bounded comparison; differences are descriptive. LAX is a retrospective station assessment, not an independent prospective forecast ledger. Missingness and airport siting limit representativeness, and different stations have different cohorts.

## Deployment verification

- C016 frozen Seattle 2025 member parity: 4 × 191,952 point predictions, zero difference, exact sampled reload. [Run](https://github.com/sguzman/aevral/actions/runs/46104173616).
- Frozen P13 calibration/distribution parity: 191,952 targets × 99 support points = 19,003,248 values, zero difference, exact reload. [Run](https://github.com/sguzman/aevral/actions/runs/46104633157).
- C017 CLI synthetic file-based training, artifact reload, forecast and no-overwrite gate: [run](https://github.com/sguzman/aevral/actions/runs/46103639138). See [CLI usage](CLI.md).
- LAX acquisition [run](https://github.com/sguzman/aevral/actions/runs/46103668570); coverage audit [run](https://github.com/sguzman/aevral/actions/runs/46103829062).
- Actual matched assessment [run](https://github.com/sguzman/aevral/actions/runs/46104016709); independent verification [run](https://github.com/sguzman/aevral/actions/runs/46153826708).
- [Pooled metrics](../../results/C018/assessment-summary.csv), [per-lead verified metrics and hashes](../../results/C018/verified/), [source hashes](../../results/C018/snapshot.sha256). Large prediction and fitted-model files are in the assessment CI artifacts (90-day retention); the Git numerical evidence remains durable.

## Live forecast

The initial live attempt failed on a conflicting 2026 report. The declared [live-only conflict protocol](LIVE-PROTOCOL.md) quarantined one timestamp (2026-05-18 04:20 UTC), without altering the frozen assessment. The retry successfully trained and reloaded the final P13 model at the 2026-11-28 14:00 UTC cutoff and generated 24 hourly predictions at 14:40:21 UTC, valid 15:00 UTC November 28 through 14:00 UTC November 29. No future observations were used as input; the output was generated 40 minutes after the forecast origin. Forecast median range 14.0054–22.7346°C. Actual live accuracy remains unmeasured until the corresponding observations become available. [Live run](https://github.com/sguzman/aevral/actions/runs/46154392792) · [Verified durable archive](../../results/C018/live/) · [Archive CI](https://github.com/sguzman/aevral/actions/runs/46156944969). Full model artifact 15267661650 (90-day retention); model SHA256, source provenance and exact output preserved in Git. C016–C018 acceptance criteria satisfied. No new campaign authorized.
