# Financial market dynamics research — C046 onward

Authorized 2026-12-12 by user approval of the proposed financial forecasting roadmap. C001–C045 remain closed. Research only; no capital deployment, real orders, credentials, account access, paid data, permission requests, or production trading. CPU-only Rust-first, locked Nix, Python stdlib for acquisition/audits. One active campaign at a time; no open-ended compute or automatic new domain beyond this program.

## Objective
Investigate accessible predictive structure in financial markets, with distributions and uncertainty first-class. Start with cryptocurrency spot markets as a data-rich laboratory; extend to equities and fixed income only after explicit feasibility gates within this approved program. Cryptocurrency is not assumed more predictable or profitable. Aevral produces forecasts and research evidence; Kairon integration is a possible downstream consumer, not authorization to modify Kairon or execute trades.

## Roadmap (conditional, freeze each campaign before execution)
| ID | Research | Exit gate |
|---|---|---|
| C046 | Public data provenance, schema, coverage, timestamp audit, cohort and target lock | Verified free data and exact causal support; no model selection |
| C047 | Classical baseline and early predictability screen | Persistence/rolling/EWMA/HAR/GARCH where appropriate; matched losses and uncertainty; prune weak or unsupported targets |
| C048 | Realized variance/volatility | Strong causal benchmark, multiscale, leverage/jump proxies and cross-asset inputs |
| C049 | Volume and market activity | Time-of-week controls; volume/trade count; liquidity only where actually observable |
| C050 | Return distributions | Conditional quantiles, density, calibration, proper scoring |
| C051 | Cross-asset dependence | Correlation/covariance, factor models, spillover prediction, PSD covariance |
| C052 | Directional and relative returns | Zero-return and historical mean controls; cross-sectional evaluation with fixed universe caveats |
| C053 | Tail risk | Quantile exceedance, drawdown/jump probabilities; rare-event uncertainty |
| C054 | Futures, basis, funding | Only independently verified historical contracts, settlement times and matched spot data |
| C055 | Multivariate and neural architectures | Bounded model budget on targets surviving early screens, strong linear/nonlinear controls |
| C056 | Spectral and causal multiscale methods | No centered filters or future leakage; matched raw controls |
| C057 | Ensembles | Equal and regularized stacking on genuine OOF errors; no assessment selection |
| C058 | Economic usefulness | Hypothetical cost-sensitive paper-only evaluation; no real orders, no profit promises; costs and execution assumptions explicit |
| C059 | Prospective validation and closure | Frozen champion and benchmark forecasts at issue time, evaluate only newly matured observations, finite preregistered duration; stop at closure |

Traditional-market branch: public Cboe volatility indices, Kenneth French factors, Treasury daily yield curve; candidate sources only, coverage and terms must be verified before acquisition. Kraken/Coinbase cross-venue robustness subject to feasibility. No historical order book or options surface assumed available; no access circumvention. Additional instruments only with documented point-in-time listing/delisting, denomination, market/session and survivorship limitations.

## Initial target contract
UTC 24/7 spot markets; BTCUSDT and ETHUSDT fixed ex-post sentinel pairs, not a representative crypto universe. Quote units USDT not USD. Origin at closed bar boundary; features only from bars closed by origin, distinguish event time from actual data availability; archive does not establish live latency. Log return ln(C_end/C_origin); realized variance sum of squared contiguous 5-minute log returns over future window; volatility sqrt(variance); quote volume and trade count sum in same interval; no overlap with past features. Candidate horizons 1h/6h/24h/7d, freeze after feasibility only. Missing bars invalidate dependent intervals; no synthetic fill, no future endpoints or silently revised histories. Distinguish forecast of realized variance from implied volatility and direction. For daily equity/treasury data use actual trading calendars and release/availability timestamps, not UTC crypto assumptions.

Initial C046 uses bounded archive probes only; no scores, no bulk acquisition. Full panel date range and split dates to be registered before outcomes are scored; chronological training/development/retrospective assessment with purged label overlap and mature-label cutoffs, separate prospective window. Cross-asset and temporal dependence accounted for; overlapping hourly targets not independent; use shared time-block uncertainty and appropriate multiplicity, retain natural and exact matched support. Prefer QLIKE on positive realized variance with explicit zero handling, MAE/RMSE or log score as appropriate; return distributions CRPS/pinball/Brier/log score, calibration and coverage. Strong baseline beats naive alone not evidence of useful financial edge.

## Acquisition and resources
Primary documentation https://github.com/binance/binance-public-data ; monthly spot kline archives https://data.binance.vision/ ; published checksum files and explicit milliseconds to microseconds switch 2025-01-01. Public availability does not settle redistribution rights; no raw exchange data in public Git or public CI artifacts until rights confirmed; commit bounded provenance and aggregate quality evidence only. Do not bypass access restrictions. Source revisions recorded with exact hashes. Alternative public Kraken historical OHLCVT https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data ; REST recent-history limits noted, no blanket full-history claim. Baseline literature: https://doi.org/10.1016/j.jempfin.2024.101524 (nonlinear models not systematically superior for realized volatility); HAR time-scale features as strong candidate. One CPU worker, 2 GiB/20 min per job, finite caps per lock. Never spend extra to rescue a negative result. No new scope without approval.

C046 closed (gap-aware final acceptance; original strict completeness gate failed and preserved). [C046 final report](046-finance-data/FINAL.md). C047 closed: [final report](047-finance-baselines/FINAL.md), 47 robust development contrasts, no robust point-return improvement. C048 closed: [final report](048-realized-variance/FINAL.md), no robust challenger improvements; C047 volatility references retained. C049 closed: [final report](049-market-activity/FINAL.md), 27 robust challenger contrasts and 14 development-only champion promotions. C050 closed: [final report](050-return-distributions/FINAL.md), 29 robust, 9 suggestive, 10 no-improvement contrasts versus unconditional Gaussian; six of eight development reference promotions, static non-Gaussian controls retained. C051 active: cross-asset dependence design, numerical lock pending; C052–C059 queued conditional on prior gate. No assessment scoring in C047–C050. No human action required.
