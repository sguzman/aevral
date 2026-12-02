# C023 weather vintage feasibility — 2026-12-02

Hourly parity CI 46806235430 and Rust 46806235421 passed. All 3845 values exactly match across 769 aligned hourly rows, including repeated hour; no first-release certification.

The approved physical forecasting scope includes weather/calendar regression. NOAA HRRR publicly archived model forecasts are a candidate, not realized reanalysis:
- https://github.com/awslabs/open-data-docs/blob/main/docs/noaa/noaa-hrrr/README.md
- https://mesowest.utah.edu/html/hrrr/
- https://repository.library.noaa.gov/view/noaa/60380

Freeze index-only discovery at 00 UTC cycles on seven dates (Jan/Jul 2023–25, Nov24 2026), leads 12/24/36 hours; at most 21 serial index requests, no full GRIB payloads, bounded response sizes, stop on denial/network error, retain hashes and raw indexes, identify exactly one 2m temperature record and byte interval per sample. This checks archive feasibility, not production publication timestamps or complete training coverage. Next inspect results, decide bounded range extraction and fixed Texas location sampling, then freeze a fresh evaluation cohort before any fitting. Do not reuse exposed 2025 H2 native holdout as confirmatory. No Kalshi requests, market replay, GPU or real money. 
