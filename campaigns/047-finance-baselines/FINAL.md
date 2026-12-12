# C047 final — classical financial predictability screen

Closed 2026-12-12. M01 run49017249455 PASS: 64 train-only fits,192 configurations,1676976 development forecasts, independent prediction parity. M02 run49018848635 PASS primary and independent replay:192 metric groups,160 paired contrasts,480 intervals,30000 circular bootstrap draws, zero assessment scoring. All 10000 draws jointly valid per block length; max adjusted endpoint replay discrepancy1.288e-14; classification replay exact. Source and prediction byte hashes matched before scoring. See ../../results/C047/m02/score/ and audit/.

| Target | Robust | Suggestive | No improvement | Priority |
|---|---:|---:|---:|---|
| RV |16|5|19|High |
| Quote volume |16|5|19|High |
| Trades |15|3|22|High |
| Return |0|20|20|Exploratory |

Both assets have robust candidate improvement for RV, quote and trades at 1/6/24h; all seven-day target improvements only suggestive. Returns show no robust improvement at any horizon. 47 robust,33 suggestive,80 no improvement out of160 comparisons. Negative results retained.

Best observed development candidates (not assessment winners) for RV: 1h multiscale,6/24/168h ridge_l10 on both assets. QLIKE proxy deltas BTC -0.221615/-0.222581/-0.175107/-0.046058; ETH -0.249586/-0.181407/-0.121141/-0.067145. Do not express as percentage of QLIKE level. Quote squared-log loss reductions BTC18.89/43.09/46.16/10.01%, ETH20.58/39.07/38.58/15.53%. Trade squared-log loss reductions BTC16.10/49.18/43.60/4.81%, ETH17.03/43.31/37.35/7.23%. Return MSE best observed reductions range0.0036–2.17%, none robust. Return distribution/tail/directional work remains in program but expensive point-return architecture search deprioritized. C048 shall compare new candidates to the strongest observed C047 development references, not merely persistence. C049 follows for activity. Seven-day lane exploratory, preserve all horizons.

Limitations: one development year, two ex-post sentinel assets, correlated overlapping targets, historical closed-bar convention, development-based prioritization, not independent confirmation, no economic usefulness or trade recommendation. Assessment remains unscored and noncommercial restriction remains binding. No raw data or forecasts published. M03 priority classification above completes C047; C048 active after lock. 
