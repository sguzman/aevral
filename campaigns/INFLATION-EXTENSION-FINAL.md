# US inflation research — final synthesis (C027–C045)

**Closed 2026-12-12.** Original C027–C039 assessment and the subsequent six authorized extension campaigns are terminal. No further research, model promotion, deployment, or other-domain expansion is authorized by this program.

## Research question and scope

Do richer economic information, nonlinear architectures, multiscale transformations, or ensemble methods improve real-time US inflation forecasting over simple controls? The original roadmap considered CPI, PCE and other targets; the actual frozen ten-task assessment and this extension used first-vintage index-derived seasonally adjusted **headline and core PCE monthly changes** (PCPI/PCPIX), forecast horizons 1/3/6/12/24 months, measured in percentage points. These are endpoint monthly changes, not cumulative inflation. Do not interpret legacy CPI wording in the roadmap or model names as the evaluated target. CPI and other series can be predictors. Original source reconciliation and target limitations remain in C027; component track C034 blocked, professional SPF archive insufficient for full-period assessment. No claim that untested targets or architectures have been evaluated.

## Evidence and campaign disposition

| Campaign | Principal result | Final evidence |
|---|---|---|
| C027–C039 | Vintage audit, classical and richer model tournament, final assessment; 9/10 original full-cohort winners classical; 0/10 development champions won either comparable assessment rank. | [Original assessment](039-inflation-assessment/ASSESSMENT-results.md) |
| C040 | Equal weighting; 70 groups, 3700 forecasts; 5/10 full-support winners at this stage, one adjusted improvement against fixed references. | [Report](040-inflation-ensembles/FINAL.md) |
| C041 | Diversity selection; 70 groups, 3526 forecasts; 4/10 full-support winners at this stage, but 4 adjusted wins vs 81 losses against C040 (490 contrasts). | [Report](041-inflation-diversity/FINAL.md) |
| C042 | Constrained stacking; 180/180 fits; 20 learned stacks, 114 family controls; matching equal pools: 0 adjusted wins, 5 losses (20 contrasts). | [Report](042-inflation-stacking/FINAL.md) |
| C043 | Regime weighting; 60 groups, 3102 forecasts; matching equal pools: 0 wins, 4 losses (60 contrasts); one tiny conditional/global improvement, not robust to all block lengths. | [Report](043-inflation-regimes/FINAL.md) |
| C044 | Causal Haar features/component forecasting; 640/640 fits; 70 distinct competitive groups plus 20 duplicate groups; 2 adjusted Haar/raw wins in 40 contrasts, neither robust across all block lengths. | [Report](044-inflation-wavelets/FINAL.md) |
| C045 | Wavelet/raw augmented ensembles; 360/360 weight fits, 80 hybrids; 0 adjusted wins vs parent and 22 losses (80 contrasts). | [Report](045-inflation-hybrids/FINAL.md) |

Campaign counts and comparisons refer to each campaign's own frozen manifest; repeated predictions and overlapping contrasts are not independent observations and must not be summed as such. The final point roster contains 693 competitive task/recipe identities (not necessarily statistically independent or numerically distinct), 20 augmentation-only controls, 37,949 competitive forecasts plus 1,092 augmentation-control forecasts = 39,041; 20 additional equal-penalty component duplicate metrics reported separately. Final C045 scoring: 2,591 point metrics, 5,144 contrasts, 246,416 matched loss rows, 15,432 intervals across three block lengths, 30 critical values. Independent score replay [48998051241](https://github.com/sguzman/aevral/actions/runs/48998051241) exact paired losses, maximum interval discrepancy 6.66e-16. [Final scores](../results/C045/m03), [independent audit](../results/C045/m03-audit), [frozen support](../results/C045/m03-lock).

## Final descriptive winners (MAE in monthly PCE percentage points)

| Horizon | Headline full cohort | MAE | Core full cohort | MAE |
|---:|---|---:|---|---:|
| 1 | Kalman level q=.01 (tied with identical family control) | .247424 | 12-month mean | .131906 |
| 3 | Classical model equal pool | .252062 | 12-month mean | .141846 |
| 6 | Diversity correlation pair | .226437 | Diversity correlation pair | .117930 |
| 12 | Full-family equal pool | .216819 | Diversity greedy5 | .127221 |
| 24 | Diversity greedy3 | .171193 | Fixed .2 | .103442 |

Full cohort n by horizon: 68,66,63,57,45 per target. Common support n=46 per task except h24 n=34. Common-support winners:
| Horizon | Headline | MAE | Core | MAE |
|---:|---|---:|---|---:|
|1|Factor mixer h4 seed137|.210368|12-month mean|.105376|
|3|Global classical family risk weights|.197438|Diversity greedy8|.095705|
|6|Classical model equal pool|.182592|Diversity correlation pair|.096288|
|12|Fixed .2|.173920|Classical model equal pool|.084416|
|24|Diversity greedy3|.164610|Classical model equal pool|.084619|

Descriptive rank is not statistically established superiority. Different support produces different winners. Family-control tie is not independent evidence. No C044 or C045 model ranks first on either comparable support scope. No C042 learned stack ranks first. C043 global risk weighting is not conditional regime evidence. No retrospective champion promotion.

## Interpretation

Simple historical controls and equal pools are strong reference points. Diversity selection sometimes wins descriptively, but many comparisons to equal pools are unfavorable. Specific learned stacking, regime, and augmentation procedures fail to demonstrate a reliable improvement over their matching parent/equal pools. Haar decomposition may improve a matched raw-history representation at specific horizons, but sensitivity-dependent improvements do not establish broad predictive superiority. C045 matched wave/raw hybrid improvements at core h1 are only ~.00426 pp, primary-adjusted intervals barely exclude zero and both alternative block lengths overlap zero. All eight hybrid designs per task failed to establish an adjusted advantage over their corresponding parent. Results do not prove more complex methods can never help.

Original probability/quantile assessment: 80% intervals under-cover; isolated favorable threshold and pinball contrasts do not establish general calibration. No extension probability fit. Short sample, overlapping horizons, changing regimes, multiple comparisons, differing support, reused historical development selection, previously exposed assessment outcomes, and approximate block inference restrict interpretation. The simultaneous intervals adjust within each campaign/task under its frozen contrast family, not across the entire research program. No prospective holdout, causal inference, trading edge, production performance, or guaranteed predictive superiority established.

## Preservation and stop condition

All authorized extension acceptance gates passed, including independent numerical and statistical replay. The original source/assessment artifacts remain hash-pinned and have finite retention; committed derived tables, scripts, manifests, reports and audit logs persist in Git. Do not claim permanent availability of raw archives. The program ends here, including negative findings and blocked/unacquired tracks; these are documented limitations, not unfinished tasks. No new acquisition, fitting, paid access, market execution or cross-domain work. Any prospective validation or new research requires separate authorization.
