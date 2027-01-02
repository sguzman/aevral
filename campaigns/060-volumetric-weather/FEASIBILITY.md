# C060 — 3D weather feasibility

## Verified

| Gate | Result |
|---|---|
| S00 index inventory | [Passed](https://github.com/sguzman/aevral/actions/runs/53284531209), six indexes, all 120 requested field/level entries present |
| S01 point decode | [Passed](https://github.com/sguzman/aevral/actions/runs/53284708354), 40 messages, 80 values, 26,943,510 GRIB bytes |
| S01R regional volume | [Passed](https://github.com/sguzman/aevral/actions/runs/53285069920), 42 messages, 29,958,078 GRIB bytes |
| Independent offline audit | [Passed](https://github.com/sguzman/aevral/actions/runs/53285332319), 400 volume cells, 2,000 atmospheric field values |

[Volume data](../../results/C060/s01r/volumes.json) · [Independent audit](../../results/C060/s01r/audit.json) · [Index inventory](../../results/C060/s00/inventory.json)

Two 00 UTC HRRR cycles, January 15 and July 15 2025, +6 h forecasts. Each site KSEA/KORD has a 5×5 native-grid patch at 925, 850, 700 and 500 hPa. Fields are temperature, relative humidity, u/v wind and geopotential height. Surface pressure from the matching cycle supplies the mask. Grid identity and center indices agree across fields. Winds are grid-relative and need rotation or grid-aware handling before geographic advection. All sampled cells were above ground, so masking of actual underground cells has not yet been demonstrated.

The January Seattle center temperature was 7.31°C at 925 hPa and 7.36°C at 850 hPa. This illustrates vertical structure in the model forecast, without establishing predictive skill. Pressure levels are not uniformly spaced in geometric height.

## Cost and limits

The regional pilot fetched about 15.0 MB of GRIB payload per cycle on average. Reading complete messages to retain small patches makes the upstream cost dominate. A naive one-cycle-per-day year would be about 5.47 GB, or about 21.9 GB at four cycles per day, before indexes, retries and overhead. These are two-cycle extrapolations, not measured corpus costs. S01 repeated some data acquired during the point pilot; no corpus was downloaded.

Forecast initialization and valid times were verified in GRIB metadata. Original historical publication times were not certified. No live-causal skill claim is justified. No model was trained and no forecast errors were measured. The sample is too small for statistical evaluation.

## Next gate

Freeze a bounded training-data pilot before acquiring a corpus. Prefer a point/chunk-efficient pressure-level archive if one can be verified, or explicitly budget native GRIB range extraction. Measure real transfer including failures. Test terrain masking at an elevated site and validate grid scanning and wind rotation.

For the first forecast experiment compare station-only, surface-only, vertical-column and surface-plus-column models on identical origins. Add 3D patches only after the column gate. Use chronological train/development/assessment periods, train-only scaling, per-lead and seasonal MAE and paired block intervals. Keep the previously examined C025 years labeled exposed. Define an availability cutoff and report uncertified vintage separately. A prospective test remains necessary for a live claim.

A new corpus budget and exact cohort are needed before acquisition. No paid compute, deployment or automated forecasts have been enabled.
