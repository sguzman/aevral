# C055 final — multivariate and neural architectures

Closed 2026-12-22. [M02 run](https://github.com/sguzman/aevral/actions/runs/51199845134) passed all gates on attempt 1. [Aggregate evidence](https://github.com/sguzman/aevral/commit/ba3fcd366a363afbe362894a1ec23dd61f5f6000) is under [results/C055/m02](../../results/C055/m02/). All 34 manifest entries were independently checked after persistence. Synthetic preflight also [passed](https://github.com/sguzman/aevral/actions/runs/51199248380).

The spot-only reconstruction matched the frozen natural panel and both prior prediction streams. The run used 120 pinned spot requests, 54,093,951 bytes, zero assessment and funding requests. All 57 new fits and 789,630 forecasts passed independent replay, including 15,828 parameters, 126 epoch diagnostics, 18 permutation digests and 15,876 optimizer steps. All 72 contrasts, 216 intervals and 18 selections were independently replayed. All 30,000 bootstrap draws were jointly valid. Maximum statistical replay discrepancy was 1.47e-14 across numeric quantities. Runtime used Python 3.13.18, NumPy 2.3.5 and Rust 1.100.1. Locked-Nix parity remains unverified.

| Target | Robust | Suggestive | No observed improvement |
|---|---:|---:|---:|
| Realized variance | 2 | 3 | 19 |
| Quote volume | 0 | 0 | 24 |
| Trades | 0 | 0 | 24 |
| Total | 2 | 3 | 67 |

## Development-only selection

Both robust contrasts concern ETH 6h realized variance. The table shows candidate minus prior-reference QLIKE and the primary 336h adjusted interval. All three block lengths had negative upper bounds.

| Recipe | Delta | Adjusted interval |
|---|---:|---|
| joint_ridge | -0.0174031 | [-0.0285353, -0.0062709] |
| random_feature_ridge | -0.0175707 | [-0.0304877, -0.0046537] |

Select random_feature_ridge for ETH 6h RV because it has the lower observed loss among robust candidates. Retain the prior reference in the other 17 tasks. ETH 6h joint_mlp and ETH 24h joint_ridge and random_feature_ridge were suggestive. No single_mlp contrast improved observed loss. No neural recipe qualified for selection.

## Limits and next gate

These results reuse 2024 development data and are specific to the locked spot information set and task definitions. The selected candidates have fewer per-origin wins than losses, despite lower average QLIKE. No assessment, prospective confirmation, trading, economic, commercial or Kairon claim follows. No global champion replacement or additional tuning is authorized by this result.

C055 is closed. C056 causal spectral and multiscale methods is the next conditional program stage. Freeze its scope and leakage controls before any acquisition or fitting. Human action none for C055.
