# C023 weather vintage feasibility — 2026-12-02

Hourly parity CI 46806235430 and Rust 46806235421 passed. All 3845 values exactly match across 769 aligned hourly rows, including repeated hour; no first-release certification.

The approved physical forecasting scope includes weather/calendar regression. NOAA HRRR publicly archived model forecasts are a candidate, not realized reanalysis:
- https://github.com/awslabs/open-data-docs/blob/main/docs/noaa/noaa-hrrr/README.md
- https://mesowest.utah.edu/html/hrrr/
- https://repository.library.noaa.gov/view/noaa/60380

Freeze index-only discovery at 00 UTC cycles on seven dates (Jan/Jul 2023–25, Nov24 2026), leads 12/24/36 hours; at most 21 serial index requests, no full GRIB payloads, bounded response sizes, stop on denial/network error, retain hashes and raw indexes, identify exactly one 2m temperature record and byte interval per sample. This checks archive feasibility, not production publication timestamps or complete training coverage. Next inspect results, decide bounded range extraction and fixed Texas location sampling, then freeze a fresh evaluation cohort before any fitting. Do not reuse exposed 2025 H2 native holdout as confirmatory. No Kalshi requests, market replay, GPU or real money. 

## Index feasibility accepted; point extraction frozen
CI 46896050602 and Rust 46896050575 passed. 21/21 HTTP200, 21 unique 2m temperature index records with bounded byte intervals. Next range-only extraction of exactly those fields, requiring HTTP206 and exact Content-Range, GRIB2 message boundaries/length, 2m temperature Kelvin units and matching initialization/valid times. Use pinned eccodes Python wrapper for acquisition/decoding glue only; Rust remains forecasting runtime. Eight fixed Texas city proxy points (Houston, Dallas, Austin, San Antonio, Midland, Abilene, Corpus Christi, Tyler), nearest grid point within 5 km; no fitted spatial weights, no weather-zone representation claim. At most 42 MB payload and 21 requests, stop on first error. Record hashes, metadata, grid coordinates, distances and Celsius/Kelvin. No fitting or publication availability certification. Pending CI; package installation and decoding not yet verified.

## Point extraction accepted; corpus pilot frozen
CI 46897031549 and Rust 46897031573 passed: 21 fields, 168 values, 26,248,300 bytes, zero issues. Next bounded 28-day Jan1–28 2026 pilot, 00 UTC cycle on target calendar date (prior local evening), fixed Central local 06/15/21 hours, corresponding UTC leads derived using zoneinfo. Eight same points, 84 indexes and 84 range requests, 672 values expected; maximum range payload 168 MB, serial spacing and stop on any error. Pilot for acquisition validation only, not scoring or fitting; 2026 January becomes exposed for weather acquisition but outcomes not evaluated here. Do not treat nominal initialization as proven historical availability. Need freeze separate full training/calibration/holdout plan before fitting. No market data or GPU.

## Expanded acquisition pilot accepted; historical corpus first shard frozen
Archived commit 7487165: 84 unique fields, 672 point values, 103392508 bytes, empty issues ledger. CI status unavailable via connector; archived CSV and log independently inspected. Freeze first historical shard Jan 1–31 2023, 93 fields, 744 point values, maximum 186 MB range payload. Same sampling, prior-evening initialization and stop-on-error policy. This is acquisition only; no model scoring or fitting. Subsequent shards require inspection of coverage and provenance. 2025 H2 remains previously exposed; fresh confirmatory cohort must be frozen before fitting. No market API, orders or GPU.

## January 2023 accepted; remaining Q1–Q2 2023 shards frozen
Commit 8182a9c: 93 fields, 744 distinct date/lead/location keys, 31 days, eight locations, 112299497 bytes, no issues; maximum grid distance 1.904 km. Freeze parallel independent monthly shards February through June 2023, 150 days total, 450 fields, 3600 values, maximum 900 MB combined range payload. Each shard retains serial request spacing and stop-on-error; limit matrix concurrency to two to bound aggregate traffic. No outcome fitting, market access, GPU or publication-time certification. Inspect every shard before extending.

## January–June 2023 accepted; second-half 2023 shards frozen
All five additional monthly directories independently inspected: February 84/672, March 93/744, April 90/720, May 93/744, June 90/720 fields/values; each has complete day and location counts, unique keys and empty issues ledger. Combined H1 including January: 181 days, 543 fields, 4344 values, 672523543 bytes. Freeze July–December 2023 monthly shards (184 days, 552 fields, 4416 values, maximum 1104 MB combined GRIB payload), two concurrent workers, serial per-shard acquisition and stop on error. No model fitting or market access; historical availability still uncertified. Inspect outputs before extending.

## Full 2023 acquisition accepted; first-half 2024 frozen
July–December logs report 552 fields, 4416 values, 685840637 bytes, zero issues. All six temperature CSVs independently checked for expected day/location counts and unique date/lead/location keys. Full 2023: 365 days, 1095 fields, 8760 values. Freeze January–June 2024 monthly shards (182 days, 546 fields, 4368 values, maximum 1092 MB combined GRIB payload). Preserve two-worker concurrency, serial requests per shard and stop on error. Acquisition only; no market access, GPU or fitting. Publication provenance remains uncertified.

## First-half 2024 accepted; second-half 2024 frozen
January–June 2024 logs report 546 fields, 4368 values, 670084804 bytes, zero issues. All six temperature CSVs independently checked for expected day/location counts and unique date/lead/location keys, including leap day. Combined 2023 and H1 2024: 547 days, 1641 fields, 13128 values. Freeze July–December 2024 monthly shards (184 days, 552 fields, 4416 values, maximum 1104 MB combined GRIB payload). Preserve two-worker concurrency, serial requests per shard and stop on error. Acquisition only; no market access, GPU or fitting. Publication provenance remains uncertified.
