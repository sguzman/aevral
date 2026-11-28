# C021 — Frozen validation carousel (v1)

Frozen before any learned-model validation scores, 2026-11-28. See [campaign contract](manifest.md). The baseline producer run is complete; independent baseline audit is pending. Do not start learned-model fits until that audit succeeds.

## Cohort and representations

Source snapshot SHA256 f8c540ba08e2adfc6040f2a8abcf1ccc902dfb2b9f430342ad871f838c18c9e2; independent origins lock fda7a58926d7244f4bab4e09779f90530bc99d8aeecc9e4685ce94eb4bf7bb19. Train 50,794 origins; validation 17,497; locked test 17,280. Every recipe uses the same origin cohort, even if it consumes a shorter history. One seed (42) for this screen. No test scoring until selection frozen. All modeled labels are 24 direct hourly MW values.

A = last 72 available hours ending origin-2, followed by 8 fixed calendar coordinates: local hour sine/cosine, weekday sine/cosine, annual sine/cosine, DST, holiday. Weekend is redundant with weekday encoding and omitted for compatibility. B = all 168 available hours followed by the same eight coordinates. Calendar at origin, known in advance. Calendar time math follows electricity.rs; no future realized covariates. Normalize load by mean and population SD of unique positive reported observations before fit cutoff; calendar coordinates remain unscaled. For residual recipes, subtract causal daily persistence from each target, divide residual by same load SD (do not center); add back daily forecast at inference. For direct recipes normalize targets with load mean/SD. This keeps all outputs in MW after inversion. Document exact information differences: A versus B is not pure architecture comparison.

## Bounded candidates

| ID | Family | Representation | Objective and fixed budget |
|---|---|---|---|
| L01 | Direct ridge | B | linear direct 24 outputs, ridge penalty 0.01 times sample count on normalized non-intercept coefficients; Cholesky with intercept unpenalized |
| L02 | Seasonal residual ridge | B | same penalty and solver; residual targets |
| D01 | Dense MLP | A | 80-64-24 tanh, direct, Adam .001, 12 epochs |
| D02 | Dense MLP | B | 176-64-24 tanh, direct, Adam .001, 12 epochs |
| D03 | Residual dense | B | 176-64-24 tanh, residual, Adam .001, 12 epochs |
| R01 | RNN | A | existing recurrent::Recurrent::new(Rnn,42), direct, Adam .001, 8 epochs |
| R02 | GRU | A | existing recurrent::Recurrent::new(Gru,42), direct, Adam .001, 8 epochs |
| R03 | LSTM | A | existing recurrent::Recurrent::new(Lstm,42), direct, Adam .001, 8 epochs |
| C01 | CNN | A | existing convolution::Temporal::new(Cnn,42), direct, Adam .001, 8 epochs |
| C02 | TCN | A | existing convolution::Temporal::new(Tcn,42), direct, Adam .001, 8 epochs |
| A01 | Attention | A | existing attention::Attention::new(42), direct, Adam .001, 8 epochs |
| T01 | XGBoost | B | 24 independent squared-error residual regressors, 100 boosting rounds, depth 4, eta .05, hist, seed42, 1 thread |
| T02 | LightGBM | B | 24 independent squared-error residual regressors, 100 rounds, num_leaves 15, max_depth 4, learning_rate .05, seed42, 1 thread |
| T03 | CatBoost | B | 24 independent RMSE residual regressors, 100 iterations, depth 4, learning_rate .05, seed42, 1 thread, CPU |

L01/L02 form the regularized autoregressive/seasonal statistical screen. Other statistical and probabilistic methods are not required in this bounded first carousel. Native boosting adapters use the existing Nix boosting shell; if availability/build/runtime blocks arise report the actual reason, do not silently replace models or change budgets. No dependency pin changes. For neural epochs, use a single deterministic xorshift64 Fisher–Yates permutation per epoch from seed42, each training origin once, no early stopping, no validation feedback, no extra feature tuning. Train only on 2016–2021. Each candidate independently capped at 45 minutes elapsed, at most four simultaneous jobs; log nonfinite or timeout failures without adding unapproved runs. Record parameter counts (tree model size and rounds where appropriate), runtime, predictions, exact fit configuration and fingerprints. Model serialization/reload parity required for finalists; existing fixed-shape architectures may need a serialization adapter, not a new architecture. 

## Selection and lock

Validation MAE pooled across identical 419,928 target rows is primary; RMSE, WAPE, bias, per-lead and per-origin peak error secondary. Compare to daily and weekly persistence, and separately to archived operator forecast (not equal issuance). Independent audit verifies target identity, row ordering, metrics and lag contract. Select at most three learned candidates with lowest finite validation MAE, ties resolved by recipe ID; if none beats daily baseline, still select best one to assess negative result. If at least one beats daily, select only those beating daily up to three. Freeze names and hyperparameters before test; refit selected recipes once on train+validation, same epoch/round budget and seed, fit scaling and climatology using pre2024 only. Score test exactly once, paired with same baseline definitions. If finalist refit fails, report, no substitution based on test data. No additional architecture/hyperparameter sweep authorized by this manifest. Report all planned candidates and failures; no claim of operational parity with the archived day-ahead benchmark.

No candidate fit has been launched yet.
