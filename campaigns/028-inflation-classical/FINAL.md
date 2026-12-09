# C028 final — classical inflation forecasting completed

C027 frozen monthly vintage cohort unchanged. B00 audited all 36 feature slots for 3026 emitted rows (2428 matured preassessment +598 assessment); 92 immature gap rows excluded. B01 12 deterministic recipes/10080 development predictions. B02 16 direct AR configurations/480 successful fits/13440 predictions. B03a 22 fixed SES/Holt/Kalman recipes/18480 predictions. B03b eight ARIMA configurations/48 successful fits/6720 predictions. B04 canonical and independent matched tournament 58 configurations, 580 recipe-target-horizon groups, 48720 predictions, 2320 metric records, no exclusions; 57 selected groups; development winners: 6 direct AR, 3 baseline, 1 ARIMA; all seven apparent MAE improvements had descriptive intervals including zero. B05 10 direct AR plus five deduplicated ARIMA final refits passed, 3397 forecasts frozen and artifact registered before outcome extraction. Overall 543 successful trained fit attempts (528 development +15 final), zero failed, zero source reacquisition, zero paid data. Fixed recipes state updates not counted as trained fits.

Final scoring run 48383058969 success. Prediction-only run 48382113183 success; exact prediction artifact 16323918143 SHA256 43850874cda7cd4c2786bcad13e4863af574dc493a075912119b49c16d632d58; scoring artifact 16323761975 SHA256 a1be8cd0f26e6081d98e682d3f9b2390307b0364f56c5c6a4f659253a432cc3d. All 15 fits and 3397 forecasts independently replayed before scoring (max prediction discrepancy 2.22e-16 pp). After prediction freeze, separate pandas/NumPy exact-key outcome join and paired bootstrap independently reproduced all 57 CI metric rows (MAE/RMSE/bias/delta/interval max difference 1.1102230246251565e-16 pp; wins/ties/losses exact). Initial independent scoring attempt hit NumPy integer seed type mismatch; cast to int and reran, no changed predictions/selection/seed or statistical recipe. Scoring output SHA256 e2e1272d5f2c53e5cdd49bd91f023d39028c85765e6818de37568dc8e95ee7bc metrics, c879b25a73c21cc4551cb992442b1da67069dc30a7374c5717d8fd9b3a0b9de2 joined. All artifact manifests verified. Canonical results in results/C028/b05-score.

## Assessment (monthly first-vintage endpoint growth, percentage points)

| Target | h | n | development winner | baseline MAE | winner MAE | delta | descriptive paired 95% interval |
|---|---:|---:|---|---:|---:|---:|---|
|Headline|1|68|ar1_ridge0|.255018543|.268694554|+.013676012|[.003346369,.024069675]|
|Headline|3|66|ar1_ridge1|.259546577|.275313925|+.015767349|[.006399314,.026880692]|
|Headline|6|63|mean12|.275351017|.275351017|0|[0,0]|
|Headline|12|57|ar12_ridge1|.229960228|.239365162|+.009404934|[.001120215,.016743799]|
|Headline|24|45|median12|.270827067|.270827067|0|[0,0]|
|Core|1|68|arima100|.132675519|.181493300|+.048817781|[.019863589,.087048206]|
|Core|3|66|trimmed12|.142576508|.142576508|0|[0,0]|
|Core|6|63|ar1_ridge0|.139662034|.174581178|+.034919144|[.004798577,.072538735]|
|Core|12|57|ar1_ridge1|.158470174|.165481394|+.007011220|[-.033450642,.045644090]|
|Core|24|45|ar6_ridge01|.168477593|.181673049|+.013195455|[-.019107011,.044533867]|

0/10 development winners beat development-selected B01 controls, 7 worse, 3 identical by construction; five descriptive paired intervals above zero, none below. Do not promote any retrospective assessment winner. Some alternative selected fixed/state-space recipes performed better in assessment; those observations are exploratory only. Retain B01 development-selected baselines and locked C028 models as controls, not evidence of universal dominance. 2021–26 retrospective assessment is now exposed and cannot serve as unseen tuning data for future campaigns. Use development folds for subsequent selection; final C039 retrospective comparison and genuinely prospective confirmation distinct. The apparent failure to generalize motivates multivariate C029; it does not prove that broader features improve forecasting. Limited 84 development origins/group and 45–68 assessment origins, overlapping targets, block intervals descriptive without familywise adjustment; long horizons few effective blocks. No live/daily benchmark or trading claims. S01 alternate exact first-vintage target not rounded BLS headline. Optional stochastic volatility deferred C037. C028 accepted and closed within approved scope.
