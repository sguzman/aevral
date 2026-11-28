# Using the frozen ERCOT forecast models

The C021 experiment predicts mean hourly system load (MW equivalent) for 24 hours after a UTC issuance origin. The models use reported load only plus deterministic local calendar features. The 2024–2025 assessment is retrospective, not a prospective operational validation.

## Input contract

Supply a CSV with exactly 168 consecutive hourly observations, oldest first, starting at origin minus 169 hours and ending at origin minus two hours. Header: `utc_end,demand_mw`. UTC timestamps use `YYYY-MM-DD HH:MM` and must be aligned to a whole hour. Values must be finite positive reported ERCO load in MW equivalent, not operator forecasts, revised substitute measurements or future actuals. The CLI rejects gaps, extra observations, nonpositive values, nonfinite values and timestamps outside this exact range. Actual publication timing must be verified by the caller; two hours is a conservative availability proxy, not a guarantee of real-time availability. The caller must collect the observations; no live download is performed.

## Inference

Once the independent audit publishes the model directories at `results/C021/final/`, verify the repository's recorded artifact hashes:

```sh
(cd results/C021/final && sha256sum -c EVIDENCE.sha256)
```

Use the existing locked development shell. Replace the example UTC origin and history path with a valid pair. For ridge:

```sh
nix develop --no-update-lock-file --command cargo run --locked --release --bin electricity_predict -- L02 results/C021/final/L02 '2026-11-28 18:00' history.csv
```

L01 is the direct ridge variant; L02 is the residual ridge variant. Both need only the Rust executable and saved `model.bin`, `scale.csv`, and `fit.csv`.

For CatBoost T03:

```sh
nix develop .#boosting --no-update-lock-file --command cargo run --locked --release --bin electricity_predict -- T03 results/C021/final/T03 '2026-11-28 18:00' history.csv
```

CatBoost requires the same pinned backend and 24 saved JSON scalar models. Temporary inference files are created beneath the current directory and removed; no optimizer, training data or target data are used. The output is CSV: `origin_minute,lead,target_utc,prediction_mw`. The origin minute is minutes since 2000-01-01 00:00 UTC. The target timestamps are hour-ending UTC.

The final audit includes a reproducible historical input fixture (`inference-history.csv` and `inference-origin.txt`) and compares the CLI's 24 predictions to the first locked-test origin for each finalist. It also checks that truncated history is rejected for ridge. The final report will record actual pass/fail evidence. No 2026 inference accuracy or live data pipeline is claimed. Do not assume archived operator forecast timing is identical to this forecast origin.

