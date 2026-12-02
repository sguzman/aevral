# C023 weather vintage feasibility — 2026-12-02

Hourly parity CI 46806235430 and Rust 46806235421 passed. All 3845 values exactly match across 769 aligned hourly rows, including repeated hour; no first-release certification.

The approved physical forecasting scope includes weather/calendar regression. NOAA HRRR publicly archived model forecasts are a candidate, not realized reanalysis:
- https://github.com/awslabs/open-data-docs/blob/main/docs/noaa/noaa-hrrr/README.md
- https://mesowest.utah.edu/html/hrrr/
- https://repository.library.noaa.gov/view/noaa/60380

Freeze index-only discovery at 00 UTC cycles on seven dates (Jan/Jul 2023–25, Nov24 2026), leads 12/24/36 hours; at most 21 serial index requests, no full GRIB payloads, bounded response sizes, stop on denial/network error, retain hashes and raw indexes, identify exactly one 2m temperature record and byte interval per sample. This checks archive feasibility, not production publication timestamps or complete training coverage. Next inspect results, decide bounded range extraction and fixed Texas location sampling, then freeze a fresh evaluation cohort before any fitting. Do not reuse exposed 2025 H2 native holdout as confirmatory. No Kalshi requests, market replay, GPU or real money. 

## Index feasibility accepted; point extraction frozen
CI 46896050602 and Rust 46896050575 passed. 21/21 HTTP200, 21 unique 2m temperature index records with bounded byte intervals. Next range-only extraction of exactly those fields, requiring HTTP206 and exact Content-Range, GRIB2 message boundaries/length, 2m temperature Kelvin units and matching initialization/valid times. Use pinned eccodes Python wrapper for acquisition/decoding glue only; Rust remains forecasting runtime. Eight fixed Texas city proxy points (Houston, Dallas, Austin, San Antonio, Midland, Abilene, Corpus Christi, Tyler), nearest grid point within 5 km; no fitted spatial weights, no weather-zone representation claim. At most 42 MB payload and 21 requests, stop on first error. Record hashes, metadata, grid coordinates, distances and Celsius/Kelvin. No fitting or publication availability certification. Pending CI; package installation and decoding not yet verified.
