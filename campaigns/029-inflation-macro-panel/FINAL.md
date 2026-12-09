# C029 final — broad macro vintage panel accepted

P00–P04 complete. 96 normalized source IDs, 9,639,173 numeric vintage cells, 322 origin months (Jan2000–Oct2026), 3,118 exact S04 cohort keys, 868 feature columns. P02 used 32,867,754 recorded external response bytes, no paid data, no FRED-MD recontact. All 82 new workbooks normalized; one parser defect caused 24 link-label misses, recovered exactly once from saved pages with no page redownload. No fitted parameters or outcome scores. Remaining 19 official catalog IDs deferred (frequency counterparts and provenance concerns); expansion beyond this catalog belongs C035, not a requirement to inflate series counts.

P03 CI run 48404684803 passed. Artifact 16335291356, SHA256 60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6, 1006889 bytes, expiry 2027-03-09T21:03:22Z, registered. Feature CSV SHA256 4e7233284df146f8ee31345ea262535334c93ea4485258a29082953c373452d8; cohort index SHA256 exactly S04 canonical. 30,912 source-origin rows; 279,496 feature positions, 224,233 finite, 55,263 missing (80.2% overall coverage). 20 duplicate-vector groups, no globally all-missing features. Four discontinued monetary reserve sources blocked after last eligible vintage freshness expires; no interpolation, older vintage fallback, or use of outcome files.

P04 independently executed local pandas pivot of each of six source artifacts by reference month and vintage; NumPy searchsorted availability selection using full coverage columns (including empty), native-frequency transformations recomputed, verified all 30,912 provenance rows and 279,496 feature positions (exact missingness, max absolute discrepancy 4.547473508864641e-13, within 1e-10 absolute/1e-12 relative), all 4,340 partition coverage records, all 7 ZIP hashes and required inner member hashes. Cohort exact SHA matched. No candidate-targets read. An initial container invocation using streaming mode was rejected before execution; reran non-streaming successfully. Replay evidence results/C029/p04/independent-replay.json.

| Partition | Origins | Finite positions | Total positions | All missing columns | Complete columns |
|---|---:|---:|---:|---:|---:|
| Train |144|83520|124992|189|535|
| Development |84|62706|72912|0|643|
| Gap |24|19857|20832|36|825|
| Assessment |70|58150|60760|36|792|
| All |322|224233|279496|0|462|

Partition coverage descriptive only. Models must fit feature eligibility, scaling, imputation, duplicate removal and selection within each fold training set, never use global duplicate groups or coverage for training decisions. No model performance claim. High-dimensional features are correlated, many sparse, and not independent series. At most 144 initial origin months per target/horizon before label maturity; no padding or fake sample expansion. C030 regularized high-dimensional forecasting is next; C028 locked baseline and model controls remain immutable; 2021–26 assessment period already exposed, no new unseen holdout claim. Artifact expiry in March 2027; preserve registries and compact derived metadata, reassess retention before future use. No human action required.
