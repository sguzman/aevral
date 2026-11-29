# Aevral

An open research laboratory for forecasting: identifying useful observations, learning temporal relationships, and measuring predictive skill across domains.

The first campaign studies neural networks for hourly air-temperature forecasting at Seattle–Tacoma International Airport (KSEA). Aevral is not restricted to neural networks or weather.

## First research milestone completed

**1.363°C MAE on the independent 2023–2025 KSEA test**, 33.34% lower than daily persistence, across 23,799 matched origins. See the [campaign report](campaigns/001-neural-weather/REPORT.md), [all experiments](results/README.md), and [independent evaluation](results/AEV-009/README.md).

![Independent forecast errors by horizon](results/AEV-009/lead-mae.svg)

## Second research milestone completed

**1.353°C MAE on the independent January–October 2026 holdout**, 1.83% lower than the original MLP and 37.67% lower than daily persistence, over 6,521 matched origins. Eleven initial architecture configurations and a 36-run multi-seed optimization comparison. [Campaign report](campaigns/002-architecture/REPORT.md) · [Independent results](results/AEV-015/README.md).

![2026 forecast errors by horizon](results/AEV-015/lead-mae.svg)

## Completed fixed-data research program

[C003–C015: comprehensive fixed-data temperature forecasting](campaigns/TEMPERATURE-PROGRAM.md). Same KSEA archive, broad model families, controlled rolling-origin development folds, bounded optimization and final retrospective ranking. C003–C015 complete. **P13 residual-tree ensemble: 1.29559°C retrospective pooled MAE**, 2.50% below the incumbent on 30,275 matched origins (726,600 targets). All 96 final evaluations measured and independently audited. [Final report](campaigns/015-tournament/REPORT.md) · [Numerical archive](results/C015/final/) · [Rankings](results/C015/final/ranking.csv). The assessment periods were previously exposed; this is not independent prospective confirmation.

## Reusable forecasting deployment

C016–C018 complete. The locally trained P13 ensemble achieved **0.91825°C MAE** on the matched 2025 Los Angeles assessment (177,744 targets), independently verified. The Rust CLI reproduced original Seattle member predictions and P13 distribution values exactly, and issued a real 24-hour KLAX forecast. [Deployment report](campaigns/018-lax/REPORT.md) · [CLI guide](campaigns/018-lax/CLI.md) · [Archived live forecast](results/C018/live/forecast.csv). Live forecast accuracy is not yet measured.

## Global temperature predictability pilot

C019 complete. Twelve airport stations screened, eight local MLPs and three P13 ensembles independently audited. **Honolulu P13: 0.668764°C pooled MAE** across 199,344 matched 2025 targets; Funchal MLP: 0.768806°C. Both retain the lowest MLP errors on synchronized origins. Historical station-series screening, not a worldwide minimum or prospective confirmation. [Final pilot report](campaigns/019-global-pilot/REPORT.md) · [Frozen cohort](campaigns/019-global-pilot/cohort-lock.csv) · [Verified numerical evidence](results/C019/assessment/).

## Research principles

- Define the forecast origin, target, horizon and information available at issue time.
- Compare every model to transparent baselines on the same cases.
- Freeze chronological train/validation/test splits; never tune on the test set.
- Publish failed experiments alongside successful ones.
- Cache raw data locally, record provenance and checksums, and keep large artifacts out of Git.
- Separate real historical backtests, prospective forecasts, and synthetic implementation checks.

## Start here

- [Ontology](ONTOLOGY.md)
- [Research roadmap](ROADMAP.md)
- [Campaign 001](campaigns/001-neural-weather/README.md)
- [Experiment 001](experiments/AEV-001.md)
- [Dataset manifest](domains/weather/ksea.md)
- [Continuation state](STATE.md)

## Development

**CPU-only Common Lisp migration is now the sole active development objective.** Research campaigns are paused. See [migration roadmap](migration/ROADMAP.md), [inventory](migration/INVENTORY.md) and [state](migration/STATE.md). GPU acceleration is out of scope. The existing dependency-free Rust implementation is retained as a reference until parity. The original Nix shell remains available during migration.

Lisp foundation (execution verification pending):

```sh
nix develop .#lisp -c sbcl --no-userinit --no-sysinit --script lisp/test.lisp
nix flake check
```

Legacy reference commands:

```sh
nix develop
cargo test
cargo run --release -- smoke
```

The smoke command learns synthetic data only; it is not a weather result. Real-data experiments and reproducibility instructions are in the campaign report.
