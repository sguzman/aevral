# C039 final assessment — independently verified results

2026-12-11 UTC. Primary scoring run [48782095284](https://github.com/sguzman/aevral/actions/runs/48782095284) passed; score artifact16522699558, SHA256 b9c4eed3387401534ac04e5159c43d2c0c7022d5fd428a5d51ff509facf2d1be. Independent replay [48792667796](https://github.com/sguzman/aevral/actions/runs/48792667796) passed; artifact16527746723 SHA256 5eb83036572e207d2ae201128818fce37012b38e53bc2db0b4e583af5fa3f2e4, expiry 2027-03-11T13:30:22Z. All605 point metrics,40 probability metrics,400 calibration bins,40 quantile metrics,32341 paired losses,1665 intervals and30 critical values independently verified. Max MAE error1.11e-16, adjusted interval error1.55e-15; actuals, point forecasts, quantiles and counts exact. No additional fitting.

## Point forecasts

Full-cohort descriptive winners, MAE in monthly inflation percentage points:
| Horizon (months) | Headline model | MAE | Core model | MAE |
|---:|---|---:|---|---:|
|1|Kalman level q=.01|.247423761|12-month mean|.131905783|
|3|Kalman level q=.01|.258875506|12-month mean|.141845687|
|6|Quarterly DFM3 q1|.238947675|Kalman level q=.01|.135883983|
|12|Fixed .2|.229960228|Fixed .2|.141291673|
|24|Fixed .2|.175479759|Fixed .2|.103442455|

Nine of ten complete-cohort winners are classical controls/models. On all-candidate common support (46 observations/task except 34 at h24), headline horizons1/3/6 favor factor mixer seed137 (.210368238), factor SSM seed137 (.198697612), and factor mixer seed42 (.183553662); the other seven winners remain the full-cohort identities. The common-support restriction changes evaluation periods, so this is not evidence of superior full-period neural forecasts.

None of the ten frozen development champions is an assessment winner in either comparable ranking. Six have lower matched MAE than latest and four lower than mean12, but none of their twenty baseline contrasts has a primary multiplicity-adjusted interval wholly below zero. This reverses the impression of stable development gains; no assessment-driven promotion.

## Uncertainty

555 fixed contrasts, 32,341 matched loss pairs; 1,665 intervals across 6/12/24-month block sensitivities. Primary adjusted counts: point6 favorable/11 unfavorable/428 overlap, probability1/30/59, quantile1/1/18; five constant probability contrasts, no unresolved primary contrasts. Joint valid bootstrap draws 9,999–10,000 across all tasks/block lengths. Negative loss delta favors new. All six supported point improvements concern core h24: fixed .2 vs latest (-.103189630), rolling CPI ET120 vs latest (-.084712245), combined quantile median vs latest (-.082542931), combined ET42 vs CPI ET42 (-.015473266), rolling CPI ET120 vs expanding CPI ET42 (-.029502675), factor GRU seed137 vs seed42 (-.027846308). No evidence of a general transferable sophisticated-model advantage.

## Distribution forecasts

Equal-weight task mean (not pooled per-observation):
| Center/distribution | CRPS | Brier >0 | Brier >=.2 | 80% coverage |
|---|---:|---:|---:|---:|
|Zero empirical|.156919969|.052340201|.289445626|.569703|
|Zero Gaussian|.156156267|.068125786|.296004322|.728193|
|CPI Ridge10 empirical|.157146968|.053402419|.296228036|.564697|
|CPI Ridge10 Gaussian|.156413099|.069270947|.295045325|.721637|

Zero Gaussian has lowest descriptive mean CRPS, zero empirical best mean Brier for both events. All four under-cover nominal80%; empirical distributions especially. Only adjusted favorable probability contrast: core h3 CPI Ridge empirical vs zero empirical Brier >=.2, delta-.030881297, interval[-.057089800,-.004672794].

Conditional quantile stump mean coverage80 61.2245% vs unconditional58.4649%; average pinball at .1/.5/.9 respectively .043205335/.104523744/.072343953 vs .041281559/.104774967/.073293918. No crossing. Only adjusted favorable quantile contrast: core h12 CPI stump conditional vs unconditional mean pinball -.001671221, interval[-.002776435,-.000566007]. One unfavorable adjusted quantile contrast. No general calibration success.

## Scope and limitations

178 new successful fits (134 point,44 calibration), all independently verified; 15 earlier classical fits reused from C028's independently verified artifact; 209 point groups, 12,162/12,490 supported rows, 328 exclusions (324 neural contiguous history windows,4 VAR joint-state); 10 professional SPF groups excluded because archive ends2020Q4; C034 component track unavailable. Fixed 2021-01-01 cutoff, as-of inputs, mature gaps allowed for new final fits. C028 outcomes were previously exposed; this is retrospective, not an untouched prospective holdout. No new fitting or promotion. Short samples, changing inflation regimes, and approximate block inference limit conclusions. Frozen prediction and score hashes, exact support, row-level losses, metric tables and all adjusted intervals are in results/C039/m03 and m04 registries and artifacts. Score artifact expiration 2027-03-11T12:24:41Z; committed aggregate tables persist independently. Full artifact archives have finite retention.
