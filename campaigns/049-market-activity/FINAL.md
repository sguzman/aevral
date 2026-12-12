# C049 final — market activity tournament

Closed 2026-12-12. M01 run49025749671 PASS:96 train-only fits,128 groups,1117984 predictions independently replayed. M02 run49026783285 PASS both statistical gates:128 metrics,96 contrasts,288 intervals,30000 jointly valid draws; maximum adjusted endpoint replay discrepancy4.164e-16. All prior fingerprints reproduced. See ../../results/C049/m02/.

| Recipe | Robust | Suggestive | No observed improvement |
|---|---:|---:|---:|
| seasonal_own |12|3|1|
| joint_activity |0|5|11|
| own_volatility |2|12|2|
| cross_activity |1|4|11|
| combined |2|5|9|
| seasonal_combined |10|3|3|
| Total |27|32|37|

Best observed development candidate by task, with robust-only promotion:
| Asset | Hours | Target | Best candidate | Loss reduction vs C047 champion | Status |
|---|---:|---|---|---:|---|
|BTC|1|quote|seasonal_own|7.39%|robust|
|BTC|1|trades|seasonal_own|8.24%|robust|
|BTC|6|quote|seasonal_own|16.09%|robust|
|BTC|6|trades|seasonal_own|14.72%|robust|
|BTC|24|quote|seasonal_combined|19.64%|robust|
|BTC|24|trades|seasonal_combined|17.86%|robust|
|BTC|168|quote|combined|13.79%|robust, exploratory horizon|
|BTC|168|trades|own_volatility|14.57%|robust, exploratory horizon|
|ETH|1|quote|seasonal_own|6.04%|robust|
|ETH|1|trades|seasonal_own|8.04%|robust|
|ETH|6|quote|seasonal_own|13.85%|robust|
|ETH|6|trades|seasonal_own|13.19%|robust|
|ETH|24|quote|seasonal_combined|16.12%|robust|
|ETH|24|trades|seasonal_own|12.87%|robust|
|ETH|168|quote|own_volatility|13.41%|suggestive; retain C047 ridge_l1|
|ETH|168|trades|own_volatility|20.74%|suggestive; retain C047 ridge_l1|

Fourteen of sixteen tasks promote a development-only challenger, with seven-day lane still exploratory. Seasonal own wins 9 of12 short-horizon tasks; seasonal combined wins3. Seasonal variants account for22 of27 robust contrasts. Largest observed reductions relative to persistence: BTC24h quote56.7354%, BTC6h trades56.6585%. These are squared-log prediction loss reductions, not raw percentage errors or economic returns. Contrasts against the development-selected strong reference are not a simultaneous test against persistence; cumulative reduction is descriptive. Additional joint/cross-asset predictors alone generally weak; do not infer causal mechanisms, actual liquidity or trading profitability. No assessment scoring, no prospective confirmation, no raw publication or commercial/Kairon reuse. Runtime receipts do not establish locked-Nix parity. Proceed C050 conditional return distributions.
