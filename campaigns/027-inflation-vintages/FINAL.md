# C027 closure — local archival verification, 2026-12-09 UTC

## Acceptance

C027 monthly conservative vintage research is accepted; no model fits or scores occurred. S00 source feasibility partial (BLS403, FRED-MD timeout); S01 exact first-vintage CPI targets accepted; S02 initial 14-series panel accepted; S03 professional archive feasibility accepted with alignment deferred; S04 locally reconstructed and independently audited. This is not a claim of comprehensive macro source coverage, daily release timing, or a verified professional forecast tournament.

Both original S03/S04 CI jobs remained queued after >30 minutes (48359136555, 48359299451). Instead of resubmission or new source downloads, existing GitHub artifacts were retrieved through the authorized connector, materialized locally, checked against registered ZIP byte lengths and SHA-256, and extracted. All EVIDENCE.sha256 and RAW.sha256 manifests verified. Exact source artifact IDs: S01 reconciled 16300967993 (1808201 bytes, 9dd1365406e937799e39b40a5197e276eda0806dee3516ca54419203a4a45a81); SPF 16305413901 (40073 bytes, d24305ce3231f1bf4e7c3077217b373372238dd45d727c95770ecf42fbb2741d); S00 16298474464 (35536 bytes, f9767a2faf7a96a3408f9aab16557af306c3a669fb3e0df5238f9bc2761a0f9d).

## S03 professional forecasts

Independent openpyxl workbook inspection: both Median_Level sheets have 233 chronological issue-quarter rows 1968Q4–2026Q4, header YEAR, QUARTER, series suffixes 1–6 and A–C. CPI1–6/A/B each have 182 numeric values starting 1981Q3; CPIC has 86 starting 2005Q3. CORECPI1–6/A/B/C each have 80 starting 2007Q1. Archived page documentation says annualized growth of quarterly-average SA index, not monthly growth. Exact horizon mapping, issue date, errata and quarterly first-vintage realization alignment remain to be verified in C036 before scoring. Archived Cleveland HTML inspected using BeautifulSoup: zero explicit hyperlinks to CSV/XLSX/XLS/ZIP/JSON files; this does not rule out a documented dynamic archive elsewhere. Daily benchmark deferred. No comparisons claimed. S03 accepted for feasibility only.

## S04 frozen cohort

Reproduced pre-score S04 locked algorithm locally from archived candidate-targets and vintage-panel. Independent pandas relational join checked the complete set of keys, label availability, all 12-slot masks, exact UTC timezone conversion and partition, and all 40 fit eligibility counts. Initial independent audit attempted to infer numeric dtype for lag masks, losing leading zero; corrected to string dtype and independently reran successfully. No keys or locked design changed. 491790 unique index-vintage cells; 674 candidate target rows; 670 matched; 3118 unique cohort keys (train1440, development840, gap240, assessment598). Key-only CSV persisted at results/C027/s04-local/monthly-cohort.csv, commit d9399a8127f4c89c31d0ea79b1030337e48509e0; re-fetched Git blob SHA 02e0e6f7d3ace03484bfa45f052e173b1abf25de EXACTLY matches local git hash-object. No target magnitudes in cohort file. SHA-256 338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111. If queued S04 later completes, compare its canonical CSV hash exactly before accepting; do not silently overwrite frozen cohort. Local generation equivalent to scripts/c027-s04-cohort.py, independent relational check separate; repository CI implementation still unverified.

Per target (both identical):

| h | Train | Development | Gap | Assessment | Matured at D1 | D2 | D3 | Final |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|144|84|24|68|143|179|203|251|
|3|144|84|24|66|141|177|201|249|
|6|144|84|24|63|138|174|198|246|
|12|144|84|24|57|132|168|192|240|
|24|144|84|24|45|120|156|180|228|

Per target/horizon: two excluded missing published first months (Oct/Nov2025); outside-archive exclusions 0/2/5/11/23; no lag-support exclusions. Only origin masks Dec2025–Oct2026 contain missing slots, identical for both targets. No independent sample-count inflation: 598 assessment rows across targets/horizons are overlapping historical months, not 598 independent months.

Locally reproduced file SHA-256 (coverage and eligibility reproducible from frozen keys; raw source data not in Git):
- coverage.csv 0a7fdd6825179d5c05f1c890e2f35df28c432a3d3f0733b3bb5b43842bd3b292
- exclusions.csv eadd0be8dbdef23e11d1bb08c44948f6a543255fdedd9616800725d4bd8c0958
- fit-eligibility.csv fec04e64a538213098720efab30c6462534f1f93438f3574beb1174015dd947a
- summary.json b8ecb5f82e7c7a551aa8650fc5e7630bee1679499fc33f3d7ddd885819f15274

C027 recorded source bytes 16080549 plus unknown S00 timeout overhead, no additional source downloads in local replay, $0 paid data, 0 fits. The Rust baseline/ingestion code remains uncompiled; local rustc/cargo unavailable. Broader panel FRED-MD, original rounded BLS release target, exact daily timing, quarterly and daily benchmark alignment deferred in appropriate later campaigns. C028 B00 may proceed using frozen cohort only, and real scores require verified ingestion and implementation tests.
