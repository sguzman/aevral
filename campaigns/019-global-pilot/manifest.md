# C019 — Global temperature predictability pilot

Approved 2026-11-28 after C016–C018 closure: start the bounded 12-location atlas pilot before multiresolution research. No expansion beyond this pilot, macroeconomic research, or new architectures authorized. [Long-term atlas roadmap](../global-temperature-atlas/ROADMAP.md). Freeze protocol before acquisition; subsequent amendments must be recorded before fitting and justified by coverage/identity, never by forecast errors.

## Scope and sampling

Twelve proposed locations (station registry below); Seattle and Los Angeles remain exposed reference points, not new holdouts. Each city means one distinct verified physical airport observation station, not a citywide average. No substitution or merging identifiers without documented metadata continuity. Ineligible sites remain in the catalog with explicit reasons; do not quietly replace them.

Primary source: IEM routine METAR/ASOS report_type=3, UTC, original temperature, dew point, altimeter, direction, speed fields; exact provider ID, network and valid timestamp checked. Verify metadata from IEM network GeoJSON and station tables, including archive start/end, coordinates, elevation and time zone. Station relocations/renames and international observation resolution must be recorded. IEM download archive: https://mesonet.agron.iastate.edu/request/download.phtml ; metadata endpoint: https://mesonet.agron.iastate.edu/geojson/network.py?network=CA_ASOS . NOAA ISD is a fallback only after a separate compatibility audit; do not silently mix sources. Initial probe uses 2022 and 2025 annual slices to expose gaps without fitting.

## Frozen benchmark

- Common calendar reference: 2015–2024 training and 2025 assessment (chosen before acquisition to permit newer airports such as Quito; no tuning on 2025). P13 out-of-fold calibration 2022–2024, with training labels strictly preceding each calibration year. Same start year for all sites; 2000–2014 not needed for this bounded pilot. If an airport cannot supply sufficient common history, exclude and document. No date selection by errors.
- Exact 72-hour temperature history, four UTC calendar features, dew point, altimeter, two wind components; existing 80-feature fixed incumbent and P13 recipes, seed 42. Same completed-hour origin convention and strict label cutoff as C018. No forecast input from future observations, reanalysis or NWP.
- Conflicting timestamps: quarantine exact union of temperature/covariate conflicts, report timestamps and counts; no selection/imputation. Identical repeats can deduplicate. Missing causal history or any missing target excludes that origin; no interpolation. Keep original annual source bytes and fingerprints. Freeze dataset before evaluation.
- Eligibility (before fitting): >=60% of possible matched origins in 2025, >=40% each calendar quarter; >=30,000 complete training origins across 2015–24, and at least 5 calendar training years with >=40% matched origins. For P13 additionally >=40% matched origins in each 2022–24 calibration year. Report all gaps, hourly/quarterly coverage and conflict counts. A provider error or malformed response is not zero observed coverage.
- Up to twelve local incumbent MLP fits (one per eligible station); plus persistence, daily persistence, training-only local calendar climatology. P13 follow-up at most four stations with eligibility, predeclared priority groups: coastal desert (Arica then Lima/Callao); tropical maritime (Honolulu then Malé then Singapore); dry interior (Phoenix); continental control (Chicago then Auckland). Selection solely by coverage and identity, not assessment error. One final ensemble per selected station plus three chronological calibration fits (16 four-member fit sets maximum); no tuning or extra seeds. If a group has no eligible station, omit its slot.
- Primary pooled MAE across each station's own matched 24 targets/origin. RMSE, lead-specific and quarter-specific errors, 24h MAE, relative skill against daily persistence; P13 CRPS and interval coverage/width. Report absolute and normalized skill separately, temperature measurement quantization, matched cohort denominators, synchronized origin comparisons where available. No claim of worldwide minimum or significance; selection on screening outcomes would need fresh confirmation.
- Preserve reproducible Rust/Nix recipes, no new dependency unless justified. CI bounded matrix with max parallel 4, per-job timeout, raw snapshot hashes and metrics durable in Git, bulk predictions/models artifacts retention stated. Separate audit of matched rows and metrics; report failures and exclusions rather than retry indefinitely. No architecture tournament or expansion until pilot report and user decision.

## Gates

1. Registry + metadata + two annual source probes (no fits).
2. Validate common-source schema/availability; implement generalized ingestion, exact conflict logs and coverage tests.
3. Acquire eligible common-history snapshots; full coverage audit, freeze eligible cohorts.
4. Run incumbent and transparent baselines; fixed P13 subset only after eligibility locked.
5. Independent score audit and report, publish station results and limitations. Stop and ask which campaign next.

The original C018 live forecast remains an archived prospective result awaiting observations; do not modify its frozen output.

## Pre-fit assessment implementation detail (2026-11-28)

Frozen cohort: [cohort-lock.csv](cohort-lock.csv); station continuity decisions: [continuity.md](continuity.md). Eight MLP and three P13 fits. Calendar climatology is the arithmetic mean of available finite hourly temperature bins from 2015–2024, grouped by UTC month and completed-hour endpoint (12 x 24 cells), with no assessment data and no imputation. If a required cell is empty, fail rather than tune or substitute. Persistence repeats the origin temperature; daily persistence repeats the last 24 completed hourly temperatures in order. Quarter metrics group individual targets by UTC completed-hour endpoint, including origins crossing quarter boundaries; the separate coverage audit counts only windows fully within each quarter. Report quarter denominators explicitly. Model scoring uses the locked matched origins and all 24 targets; source artifact SHA and individual CSV hashes must match the archived evidence.
