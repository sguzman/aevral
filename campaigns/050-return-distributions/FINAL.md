# C050 final — conditional return distributions

Closed 2026-12-12. M01 run49029156919 passed independent numerical replay: 8 tasks, 56 groups, 489118 development distributions, 11249714 quantiles, 42 synthetic CDF/density cases. M02 run49030051255 passed primary and independent statistical replay: 56 aggregate metrics, 1288 quantile diagnostics, 280 interval groups, 560 reliability bins, 32 descriptive same-family contrasts, 48 primary contrasts, 144 simultaneous intervals, 30000 jointly valid draws. Evidence ../../results/C050/m02/; exact prediction fingerprint fbf8680f20111b966922337aa9d4ac2d63da25e01861722046cc97f8d72b7047 reproduced. Maximum mean pinball replay discrepancy 3.46945e-18, adjusted upper endpoint 1.56125e-17, max-t critical value 3.59713e-14. All frozen tolerances passed.

29 robust, 9 suggestive, 10 no observed improvement against unconditional Gaussian. Best observed mean pinball reductions (equal-weight fixed grid, not exact CRPS):

| Asset | Hours | Best observed | Reduction vs Gaussian | Classification | Development reference selection |
|---|---:|---|---:|---|---|
| BTC | 1 | empirical_multiscale | 10.20% | robust | empirical_multiscale |
| BTC | 6 | empirical_multiscale | 6.86% | robust | empirical_multiscale |
| BTC | 24 | empirical_static | 3.52% | robust | empirical_static |
| BTC | 168 | t5_static | 0.99% | suggestive | normal_static retained |
| ETH | 1 | empirical_multiscale | 10.91% | robust | empirical_multiscale |
| ETH | 6 | empirical_multiscale | 7.83% | robust | empirical_multiscale |
| ETH | 24 | empirical_multiscale | 4.30% | robust | empirical_multiscale |
| ETH | 168 | t5_static | 1.29% | suggestive | normal_static retained |

Six of eight tasks promote a robust development-only candidate relative to normal_static. Retain both static non-Gaussian controls in future comparisons; no inferential superiority against those controls established. Descriptive conditional empirical reduction relative to static empirical: BTC 1h 3.32%, 6h 1.37%; ETH 1h 3.63%, 6h 2.06%, 24h 0.00215% (essentially tied). At BTC24h every conditional candidate worsened its same-family static comparator. At 168h every conditional model worsened the Gaussian and its own static family. Static shape improvements explain much of apparent conditional gain; robust against Gaussian does not establish time variation. Positive-return Brier scores remain close to 0.25 (secondary descriptive diagnostic, not a directional edge test). Continuous densities only: no comparable empirical log-density claim. Quantile ties, inclusive coverage, bin counts and interval widths retained in aggregate diagnostics. No additional post-hoc hypothesis tests.

2024 repeatedly reused development; no independent assessment or prospective confirmation, no alpha/trading conclusions, no raw publication or commercial/Kairon reuse. Linux runtime receipts are not locked-Nix verification. C050 closed; activate C051 cross-asset dependence design next under existing finance program, no new sources or compute until frozen.
