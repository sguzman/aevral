# C060 — Volumetric weather forecasting

Status: feasibility S00/S01/S01R complete and independently audited. See [FEASIBILITY.md](FEASIBILITY.md). Corpus acquisition and forecast experiments await a separate exact cohort and budget. Separate from closed C025 and the closed financial program. User authorized a new 3D weather investigation on 2027-01-02.

## Research question

Does vertical atmospheric structure improve 1–24 h station temperature forecasts beyond station history and the surface spatial information tested in C025? Later gates may test regional volumes and full-field prediction. No skill is assumed.

## Starting evidence

[C025 final](../025-spatial-grid/FINAL.md) used 3 km HRRR surface analyses at KSEA/KORD. Its regional ridge improved on station ridge by 3.06% on 2025 common support but did not displace the original station MLP overall. Analysis lags were nominal, not certified historical release times. [S05](../025-spatial-grid/S05.md) closed the archived forecast route under its budget and provenance gates.

## S00 — bounded vertical-source inventory

Inspect NOAA HRRR pressure-product GRIB indexes for 00 UTC cycles on 2025-01-15, 2025-07-15 and 2025-04-15, leads 00 and 06 h. At most six index requests, 2 MiB per index, serial, stop on error, no GRIB payload or fits. Record exact URLs, retrieval time, SHA256, selected records, levels, byte offsets and issues. Index presence alone does not establish data decoding, historical publication time, license, complete coverage or transfer feasibility. Source https://registry.opendata.aws/noaa-hrrr-pds/ and prior C023 bounded range extraction.

## Conditional gates

| Gate | Deliverable |
|---|---|
| S01 | If S00 passes, freeze a small byte-capped GRIB range decode pilot for temperature, humidity, u/v wind and height on 925/850/700/500 hPa. Verify units, grid geometry, below-ground masks and forecast vintage; assess costs before corpus acquisition. |
| S02 | Freeze source, availability rule, matched cohorts, splits, resource cap and missingness policy. Compare station, surface, column and surface+column before small volume patches. Block live claims without publication evidence. |
| S03 | Fit bounded ridge controls and a modest nonlinear comparator on training only. Score chronological development and frozen retrospective assessment on identical origins, per lead/season/site, with paired block intervals and failure ledger. |
| S04 | Only if justified, freeze a separate small volumetric encoder experiment against matched controls. Full-field and probabilistic prediction require separate scope and budgets. |

Use past-only inputs, explicit pressure/height and terrain masks, no future analyses. Keep forecast vintages separate from analyses and reanalysis. C025's exposed years are not fresh confirmation. No paid services, GPU, deployment or market activity. No corpus acquisition or model fitting authorized by S00. Record actual failures and costs. Stop at gates if evidence is insufficient.
