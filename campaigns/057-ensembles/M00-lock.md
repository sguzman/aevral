# C057 M00 — chronological ensemble lock

C056 closed without a robust prior-reference improvement. Test whether equal averaging or regularized stacking improves 18 BTC/ETH spot RV, quote and trades tasks at 1h, 6h, 24h. Reuse the C054 natural panel and C055 frozen C047/C049 reference streams. C055 study-specific selections remain recorded. No assessment, futures, funding, paid data, GPU, trading or Kairon.

## Chronology

Use natural training rows from 2020–2023 and development 2024, exact pinned natural SHA256 3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f. Two expanding OOF folds predict 2022 from 2020–2021 and 2023 from 2020–2022. Require training origin plus horizon strictly before fold boundary; validation origin plus horizon strictly before next boundary. Fit final base models on 2020–2023 with labels mature before 2024, predict 2024 only. Check exact origin support and fold boundaries independently. Mask development outcomes before all fitting and prediction. No assessment rows.

## Fixed models

Own-asset features are trailing 1, 6, 24, 168h signed log return, log-floor RV, log1p quote, log1p integer trades, followed by UTC hour and weekday sine/cosine. All available at origin. Targets are log(max(RV,1e-12)) or log1p activity. Base 1 is trailing 1h target times horizon in raw units, then transformed. Base 2 is the training hour-of-week transformed target mean shrunk toward global mean with 24 pseudo-observations. Base 3 is ridge on train-standardized features, intercept unpenalized, MSE plus 0.1 squared coefficients. Fit transformed target minus base 2 for activity, transformed target directly for RV. Restore activity offset at prediction. Exact constant input columns map to zero. All statistics are fit only on each fold's training rows. Invert transformed forecasts with exp floored at 1e-12 or expm1 clamped to zero.

Equal ensemble averages the three transformed forecasts. Stacking fits nonnegative weights summing to one on pooled genuine OOF transformed forecasts and outcomes only, minimizing mean squared transformed error plus 0.1 times squared distance from equal weights. Solve all seven nonempty active sets of the three-weight quadratic with deterministic tie order by bitmask; reject negative weights, choose minimum objective. No intercept, tuning or development fitting. Freeze weights before 2024 prediction. 54 ridge and 54 seasonal fits, 18 stack fits, three base forecast streams per fold. Keep coefficients and per-origin forecasts ephemeral.

## Evaluation

Compare each of three bases and two ensembles to the frozen prior reference, plus stack to equal. Score raw forecasts with RV QLIKE r-ln(r)-1, r=max(y,1e-12)/prediction, or squared log1p activity error. 108 contrasts, 324 intervals. Shared circular UTC-hour bootstrap 8784 hours, 10000 draws per 168/336/672h block length, PCG64 seed 20261212 reset per length, final block truncated. Exact masks, sample SD and simultaneous 95% higher quantile maximum absolute standardized centered deviations across all nonconstant contrasts. Require 9500 jointly valid draws. Robust requires negative delta and all adjusted upper bounds negative. Select lowest-loss robust challenger against prior per task, otherwise retain prior; fixed recipe-order ties. Report stack versus equal separately. No global promotion or profit claim.

## Gates and budget

Independent implementation reconstructs folds, train-only preprocessing, base fits, OOF predictions, constrained weights, forecasts and statistics. Static/linear numeric tolerance 1e-10+1e-8*abs(reference); exact keys, counts, signs and hashes. Synthetic tests include label mutation, fold purge, constant features, constrained boundary and interior solutions. Freeze source pins before historical access. One bounded historical run, 120 pinned spot GETs maximum, 240 MiB total, 2 MiB ZIP/8 MiB CSV, sequential >=1s spacing, 15s socket timeout, no retries or redirects. CPU 2 GiB/20min job, 14min execution. Persist aggregate evidence, hashes, runtime and sanitized interruption receipts only. No automatic retry. Locked-Nix parity reported separately. Close after independent replay and report.
