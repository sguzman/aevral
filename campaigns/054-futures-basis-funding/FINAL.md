# C054 final — incremental historical derivatives predictability

Closed 2026-12-13. M01 gap-aware inventory verified 360 archives, 262488 valid price rows and87216 matched symbol-hours. Funding excluded because settlement semantics unresolved. M02 run49137102376 passed primary and independent causal panel replay, evidence bc11e65a84384a6b0cff11efe5a9c3a5ec205c93: natural322528, matched320608, 1920 exclusions all training; 69874 development keys retained. M03 run49147367585 and Rust checks49147367481 successful; evidence 2589150255d7981344477d2f1c3302b816b5b5e3 under ../../results/C054/m03/. Exact M02 panel fingerprints reproduced. Each M02 and M03 restoration used480 pinned GETs and64097190 bytes; zero assessment and funding requests. M03 all160 fits,1397480 transformed/raw predictions,349370 sanity values,2728 calibration records,4240 fit rows independently replayed. All120 contrasts and360 intervals reproduced with30000 jointly valid draws. Max transformed prediction discrepancy7.709388682997087e-13; raw8.1195831298828125e-3 within locked scale-aware tolerance; sanity exact. Max adjusted upper replay discrepancy4.163336342344337e-17, critical value3.552713678800501e-15; signs, ties, classifications, selections exact.

| Target | Robust | Suggestive | No observed improvement |
|---|---:|---:|---:|
| Point return |0|10|14|
| Direction |0|5|19|
| RV |5|14|5|
| Quote volume |1|10|13|
| Trades |0|10|14|
| Total |6|49|65|

By recipe basis0/26/14, derivatives_activity3/13/24, all_derivatives3/10/27. By horizon1h4/9/17,6h1/16/13,24h1/12/17,168h0/12/18. BTC2/18/40, ETH4/31/25. Basis alone never robust. Point-return, direction and trades show no robust incremental improvement. No robust 168h result.

## Selected development-only references (within this study)

| Asset | H | Head | Recipe | Candidate minus spot loss | Primary 336h adjusted interval |
|---|---:|---|---|---:|---|
| BTC |1|RV|all_derivatives|-0.0308860937887973|[-0.0474598428674099,-0.0143123447101847]|
| ETH |1|RV|all_derivatives|-0.0129497786732252|[-0.02270690830129697,-0.00319264904515349]|
| ETH |6|RV|all_derivatives|-0.00934689616482179|[-0.01753026034169118,-0.00116353198795239]|
| ETH |24|quote|derivatives_activity|-0.00172140701912555|[-0.00301437670206512,-0.000428437336185971]|

All upper endpoints negative at all three lengths. ETH24h quote relative squared-log loss reduction0.959215880102809%; RV differences absolute QLIKE units. Additional robust but not selected BTC1h RV activity delta-0.0193293569146295 and ETH1h RV activity delta-0.0115439464721877. Retain matched spot reference in36/40 groups. Not global champion promotions: C054 spot design is a matched attribution control, not exact prior C047–C053 champion. All four selected models are development-only. Robust RV average loss reductions coexist with fewer than half per-origin wins; no causal mechanism or tradable edge inferred. Funding parked; no further search to rescue negatives.

## Closure and limits

2024 reused development, no independent confirmation, assessment, prospective testing, execution/economic claims, commercial/Kairon reuse or raw redistribution. Locked-Nix parity remains unverified. C054 closed; C055 conditional bounded multivariate/neural architecture study next under approved FINANCE-PROGRAM.md, prioritize surviving volatility/activity targets with strong matched controls, direction/distribution lanes only if frozen scope warrants; no new acquisition or fitting before lock. Human action none.
