# C057 final — chronological ensemble forecasting

Closed 2026-12-22. [M02 run](https://github.com/sguzman/aevral/actions/runs/51218731030) passed all gates. [Evidence commit](https://github.com/sguzman/aevral/commit/550ab5f6ce6bbfe52bb4918270b13cc81f1cb7a6) contains 32 manifest entries independently verified after persistence. [Synthetic preflight](https://github.com/sguzman/aevral/actions/runs/51218315485) passed.

The experiment trained 54 ridge and 54 seasonal models across two expanding out-of-fold periods and the final training window. It fitted 18 constrained stacks using only 2022–2023 out-of-fold forecasts. Independent replay verified 311,742 OOF rows, 157,926 development forecast rows and all weights. All 108 contrasts and 324 intervals passed replay with 30,000 bootstrap draws. The run used 120 pinned spot requests and 54,093,951 bytes, with zero assessment or funding requests. Locked-Nix parity remains unverified.

| Comparison | Robust | Suggestive | No observed improvement |
|---|---:|---:|---:|
| Five challengers vs prior reference | 1 | 2 | 87 |
| Stack vs equal ensemble | 3 | 11 | 4 |

The sole robust improvement over the prior reference was the single ridge base (base3) for ETH 6h realized variance, with QLIKE delta -0.016916. Select it for this study only. Retain prior references for the other 17 tasks. Neither ensemble qualified against the prior reference. Stack improved over equal averaging for BTC 1h and 24h quote volume and ETH 24h trades.

These are reused 2024 development results. No global champion replacement, prospective confirmation, economic or trading claim follows. No assessment was scored.

C057 is closed. C058 hypothetical cost-sensitive evaluation is the next conditional roadmap stage. Its scope and assumptions must be frozen before execution. C059 remains queued.
