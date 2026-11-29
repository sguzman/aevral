# Migration inventory

Frozen reference commit: [474352f76abd](https://github.com/sguzman/aevral/commit/474352f76abd18b502ae21eae6dbc72aca3cfdb3). This is a first-pass source inventory, not a claim of complete port coverage.

| Family | Reference | Gate |
|---|---|---|
| MLP, dense, SGD, Adam | src/lib.rs, src/dense.rs, src/adam.rs | M02 |
| Recurrent RNN/GRU/LSTM | src/recurrent.rs | M03 |
| CNN/TCN | src/convolution.rs | M03 |
| Attention | src/attention.rs | M03 |
| Architecture/configuration, optimization and additional neural recipes | src/architecture.rs, src/features/tournament/neural.rs, neural/, optimization.rs | M03 |
| Statistical models | src/features/tournament/{arima,autoreg,basis,cart,decomposition,dynamics,forest,gp,kalman,kernel_features,kernel_linalg,kernel_ridge,latent,linear,local,markov,mars,neighbors,random_learners,representation,robust,smoothing,sparse,switching,symbolic,alternative}.rs | M04 |
| CPU boosting/SVR/upstream | src/features/tournament/{boosting,svr,upstream}.rs, src/electricity_boosting.rs | M04 |
| P13 and model persistence | src/features/tournament/{p13,artifact,deploy}.rs | M04/M07 |
| Features and weather inputs | src/{weather,windows,covariates,features}.rs, features/tournament/station.rs | M04/M05 |
| Global/weather/electricity/multiresolution assessment | src/{benchmark,electricity,electricity_fit,global_assessment,global_audit,lax_assessment,multiresolution,multiresolution_assessment,multiresolution_audit,weather_audit}.rs | M05/M06 |
| Deployment and specialized binaries | src/main.rs, src/weather_cli.rs, src/bin/ | M06/M07 |
| Research scripts | scripts/, campaigns/ (Python, JS, AWK, Bash, Rust helpers) | M05/M06 |
| Existing workflows and locked artifacts | .github/workflows/, results/, campaigns/ | M06/M08 |

Before final acceptance expand to per-file and per-public-interface disposition, tests and evidence. Keep historical scripts runnable at their pinned commit; no bulk deletion. Existing workflows may serve as reference regression tests, not authorization for fresh research.

Neural per-source audit: [NEURAL-COVERAGE.md](NEURAL-COVERAGE.md). M03 model-level gate verified in CI 46314958111; integration remains later gates.

M04 foundation: kernel_linalg.rs and linear.rs numerical core ported to lisp/stat-linalg.lisp (13812 comparisons verified); original one-step QR in autoreg.rs is distinct and also verified. Next use verified linear algebra in autoregressive/kernel model ports. Physical feature, reporting and fold code remain later gates.

M04 autoreg.rs numerical core and windows.rs Calendar::Both/weather.rs year_start ported in lisp/autoreg.lisp. All 10 C005 AR/ARX/VAR/VARX labels plus 2 C012 ARX-only orders; exact one-step QR semantics, calendar UTC year range, recursive rollout, adjacent VAR transition and impulse checks. 842 comparisons verified; campaign preflight and reporting later. Statistical coverage remains open.
