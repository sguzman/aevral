# C058 final — hypothetical cost-sensitive usefulness

Closed 2026-12-22. [M02 run](https://github.com/sguzman/aevral/actions/runs/51222708748) passed all gates. [Evidence commit](https://github.com/sguzman/aevral/commit/ffa551941022733e78cc8466a0e31136020e8eba) contains 26 manifest entries independently checked after persistence. [Synthetic preflight](https://github.com/sguzman/aevral/actions/runs/51222356531) passed after Rust type annotation and vectorized replay fixes.

## Results

The matched 2024 development sample contains 1,463 six-hour intervals per asset. All 40 scenarios passed independent accounting replay, maximum absolute discrepancy 5.12e-13. The run reproduced and replayed the frozen C057 forecasts and prior references. It used 120 pinned spot requests, 54,093,951 bytes, zero assessment or funding requests.

At 10 basis points per unit of one-way turnover, fixed-notional net P&L sums were

| Strategy | BTC | ETH |
|---|---:|---:|
| Cash | 0.0000 | 0.0000 |
| Full long | 0.9296 | 0.5861 |
| Trailing RV sizing | 0.4325 | -0.0928 |
| Prior forecast sizing | 0.5290 | 0.1573 |
| Study-selected sizing | 0.5290 | 0.1506 |

Units are cumulative P&L per unit of fixed notional, without compounding. Full long had the highest net sum for both assets at all four cost assumptions. ETH study-selected sizing had lower per-period net volatility than full long at 10 bp, 0.01112 versus 0.01656, and lower cumulative drawdown, 0.5098 versus 0.5133. At 25 bp its net sum was negative, -0.0670. BTC selected sizing equals prior sizing by construction.

The scenarios use illustrative one-way costs, a 1% six-hour target and long-only exposure capped at one. Entry, changes and liquidation at gaps or the end incur costs. No observed spreads, impact, latency, taxes or financing are available. Fixed-notional accounting omits weight drift and compounding. These reused development results do not establish tradable profitability or an optimal strategy. No strategy was selected from these outcomes. Locked-Nix parity remains unverified.

C058 is closed. C059 prospective validation and closure is next in the conditional roadmap. Freeze issue-time forecasts, the evaluation duration and maturity rules before collecting new observations.
