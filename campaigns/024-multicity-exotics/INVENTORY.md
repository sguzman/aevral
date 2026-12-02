# C024 prior evidence audit and literature shortlist — 2026-12-02

This is a family-level audit, not proof that every source symbol or historical variant was searched. Source of truth is the referenced manifests and numerical registries. No C024 fits yet.

## Existing work (do not reinvent)
- C001/C002: fixed 80 inputs = 72 past temperatures + daily/annual sin/cos + origin dewpoint, pressure and two wind components; 24 hourly outputs. MLP64 SGD incumbent. Recurrent GRU/LSTM, CNN/TCN, attention tested.
- C004–C008: linear/additive, AR/ARX/ARIMA/ETS/Kalman/switching/GARCH, trees/official boosting, kernel/local/GP/SVR, Fourier/Haar/SSA/DMD/EDMD/reservoir/ELM/Markov/symbolic. See [program](../TEMPERATURE-PROGRAM.md) and campaign manifests.
- [C009 manifest](../009-neural-revisit/manifest.md) and [measured pooled results](../../results/C009/pooled.csv): 17 families including DLinear/NLinear, TiDE-style, N-BEATS/N-HiTS, compact PatchTST-style, diagonal SSM and soft MoE. Important correction to initial brainstorm: PatchTST-style WAS measured. Its single-temperature channel and 72h nonoverlapping patches did not test original multichannel shared weights/long context. Pooled p6/p3 MAE 1.60553/1.61095 C; TiDE64 1.56844; fixed diagonal SSM16 1.72208. These are budgeted historical results, not matched evidence against a newly implemented full architecture.
- [C011](../011-feature-engineering/manifest.md): lagged weather, pressure tendency, gradients, spectral and other causal features already explored. New multivariate history is not identical information to original 80.
- [C013](../013-ensembles/manifest.md): equal mean/median, convex global/lead, ridge stack, seasonal/spread gates and diversity-aware greedy ensemble. Do not call these novel. [C014](../014-probabilistic/manifest.md): 24 marginal distribution/interval recipes, including P13 and residual analogs; no coherent joint path construction in those recipes.
- [C015](../015-tournament/REPORT.md): 96 verified outcomes, P13 1.295590 vs E08 1.304066, MLP 1.328789 C on exposed 2023–Oct2026 pooled KSEA. E08 exact four members I=MLP64, L=LightGBM, R=local ridge, M=Adam MLP80; P13 depth-two leadwise residual distribution tree conditioned on E08 center and member spread; 99 supports, issued median. Preserve exact comparator.
- [C018](../018-lax/REPORT.md): KLAX 2025 P13 .918251 vs local MLP .945110; transferred KSEA MLP 1.810404 worse than persistence 1.225246. Local/global transfer is a genuine research question, not assumed benefit.
- [C019](../019-global-pilot/REPORT.md): 8 MLP sites and 3 P13 sites; PHNL .668764 P13, KPHX 1.211063, KORD 2.008695. Site-specific coverage and quantization differ. [C020](../020-multiresolution/manifest.md): ten sites, 100 fits, 2024/2025, no MR improvements (ROADMAP). New context experiments must use exact matched controls, not repeat coarse summary MLP.
- C022 exposed short 2026 weather/market samples and guidance; no permission to use market data. C023 unrelated physical electricity results closed.

## Source-backed architecture shortlist
Sources are original abstract/repository or publisher descriptions inspected during planning; they motivate mechanisms, not claims of superiority on our task. Before coding each family verify full method, equations and official code/license; native adaptations explicitly labeled, no false official parity.

| Family | Source | Mechanism / differentiator | Prior overlap |
|---|---|---|---|
| iTransformer | https://arxiv.org/abs/2310.06625 | Variate tokens, inter-variable attention | compact temporal attention only |
| PatchTST | https://arxiv.org/abs/2211.14730 | Shared channel-independent patch encoder, longer context | C009 single-channel variant measured; revisit only with distinct mechanism/context |
| TSMixer | https://research.google/blog/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/ | Time and feature mixing | ordinary MLP/residual MLP not same |
| TimeMixer | https://arxiv.org/abs/2405.14616 | Decomposition, multiscale past/future mixing | C020 summary features negative; different mechanism |
| TimesNet | https://arxiv.org/abs/2210.02186 | Period-based 2D representations | Fourier projections and CNN separate |
| FITS | https://arxiv.org/abs/2307.03756 | Learned complex-frequency interpolation | Fourier ridge separate |
| ModernTCN | https://github.com/luodhhh/ModernTCN | Modern depthwise temporal convolutions and feature/variable mixing | earlier narrow CNN/TCN |
| S4 | https://arxiv.org/abs/2111.00396 ; https://github.com/state-spaces/s4 | Structured state space; prefer documented S4D variant with complex modes if feasible | fixed real diagonal learned decay tested |
| Mamba | https://arxiv.org/abs/2312.00752 | Input-dependent selective state dynamics | previous diagonal SSM input-independent |
| Graph WaveNet | https://arxiv.org/abs/1906.00121 | Adaptive graph adjacency and temporal convolution | no matched spatial station tournament found |
| Chronos-2 | https://arxiv.org/abs/2510.15821 | Frozen group-attention multivariate/covariate forecasting | pretrained weights previously excluded |
| TimesFM | https://github.com/google-research/timesfm | Alternative frozen forecasting checkpoint | feasibility only, pin exact version |
| Joint paths | https://arxiv.org/abs/1302.7149 ; https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.4436 | Empirical rank shuffle and copula dependence, preserve margins | C014 marginals only |
| Multivariate scores | https://ascmo.copernicus.org/articles/11/23/2025/index.html | Energy/variogram and transformed outcomes | extend scalar CRPS |

Additional candidates beyond finite queue, not authorized automatic expansion: neural spline/flow trajectory generator, diffusion generator, Moirai, further graph or foundation models. A CPU resource block is legitimate; don't substitute toy architectures under original names.
