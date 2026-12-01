# C022 daily precipitation discovery — 2026-12-01

Temperature exploratory assessment is closed with insufficient evidence of a robust economic edge, not a claim that none exists. Nov30 bounded replay 46728946298 passed but Dec1 price archive HTTP404, no scoring; previous evidence remains immutable. Midnight daily-low candidate remains exploratory (Nov28/29 five events, ten contracts, freshness sensitivity). No further temperature retuning.

## Settlement gate

Primary references: ForecastEx initial filing 2025-08-27 https://www.cftc.gov/filings/ptc/ptc08272529709.pdf Appendix A p4; July 2026 compilation https://www.cftc.gov/filings/orgrules/rules07312613568.pdf p57. Both specify WR/WS plus three-letter region identifier, NWS daily climatological report version 1, daily precipitation/snowfall occurrence including trace or record designation, last trade 23:59 local target date, no early resolution. Verify current product-specific terms and effective regime, region-to-station mapping, reporting day and first-release availability before accepting labels. No assumption that RTMA grid, METAR rain, daily totals or corrected reports are equivalent. Missing/ambiguous values excluded. Daily snow is inventory only; monthly rain/snow require separate locks.

## Bounded market discovery

Inventory finalized historical pair and price archives Nov16–30 CT (15 days) using official public S3 endpoints previously verified. Record HTTP status, bytes and SHA256; no current-day mutable pair archive. Identify WR/WS product candidates by code, retain raw contract suffix and observed expiration without guessing target dates. Count unique contracts, complementary binary candidates, paired marks and per-product/date coverage; inconsistent identities/payouts explicitly flagged. Record source rows for candidate products. No forecast fitting, ranking or scoring in this step. If no active historical daily rain coverage, report insufficiency and consider monthly precipitation under separate rules. Next confirm station/version and actual settlement dates; use chronological first-release CLI labels; then climatology, persistence/seasonal logistic, operational precipitation guidance and calibrated occurrence models, compared against causal market marks. Trace precipitation needs explicit verification. Paper-only, CPU-only, no orders or fill claims.

## Initial inventory outcome

CI 46740434608 and Rust 46740434594 passed. All 30 archives HTTP200; zero WR/WS matching contracts, zero marks or labels. This is a filter-specific negative result, not proof of universal absence. Reacquire exact checksum-matched inputs and inventory every product prefix without filtering, including sample contract identifiers and per-source coverage. No change to prior evidence. Review alternative identifiers and monthly precipitation coverage before deciding next family. No forecasting until market evidence exists. Audit execution pending.

## Final bounded availability finding

Unfiltered audit 46742960828 and Rust 46742960979 passed; all 30 exact historical sources reproduced. 917 distinct prefixes. No WR/WS prefix; no TS prefix. TR-prefixed products are TRCAS, TRFLS, TRILS, TRNYS, TROPA, TRSIF, TRTXS, not evidence of monthly rain (identifier semantics need authoritative product terms; do not conflate prefix alone with a precipitation contract). No verified daily or monthly precipitation cohort. Defer daily rain, monthly rain and monthly snow on insufficient observed market evidence rather than claim global nonexistence. No precipitation training, scoring or fills. All source evidence retained.
