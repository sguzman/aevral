# Phase 1 cohort and primary horizon lock — before scoring
2026-11-28. Source depth audit 46178568882 and cohort probe 46178757536 completed. 61 market archive files, 4,247 unique fixed-hour pairs, 983 unique contracts, 251 distinct city-hour events. Official hourly settlement CSVs available only Nov16–27 (12 local dates each city). The original hourly contract filing (https://www.cftc.gov/filings/ptc/ptc08272622381.pdf) references Weather Underground; current terms use RTMA. Independent settlement-rule guide https://minutetemp.com/robinhood/hourly dates the RTMA switch to Nov23. Use Nov23–27 as conservative current-regime market evaluation window, subject to actual binary payout parity and verification of official effective notice. Do not assume earlier market outcomes are RTMA. Nov16–22 CSV observations are a physical training/calibration candidate, not evidence of same-regime market pricing. Current exact location grid registry remains to be verified before long NOAA archive extraction.

Primary fixed cutoff 12:30 America/Chicago (18:30 UTC in this window), target 13:00 CT (19:00 UTC). Other horizons 15/60/120 minutes coverage-only until explicitly frozen in a later evaluation. Choose 30 minutes because sample 60-minute quotes began seconds after noon, not because of any measured accuracy. Market probability proxy latest actual pair at or before cutoff, at most 30 minutes old; exact timestamp incl fractional seconds; no later prints, end prices or post-resolution settlement data as predictors. No executable quote claims. Independently compare official exchange settlement price for both sides (1/0) with threshold of official hourly temperature; missing or conflicting payouts exclude from evaluation. Actual outcome and mark in separate files in downstream training/forecast pipeline. All thresholds of city-day grouped together. Test only Nov23–27 (max25 city-days; too small for established edge). No training or calibration on those dates, no optimization from those scores. Physical pilot training Nov16–19, calibration Nov20–22, use only known-at-cutoff CSV values and all eligible hours if comparable lead, no cross-date fit/cal leakage. This tiny pilot cannot establish robust calibration or market edge: label exploratory, report uncertainty and seek longer exact-grid NOAA histories when registry confirmed. HRRR/NBM archive must have verified issue availability, not presumed vintage. For prospective 30-day ledger keep mark and executable quotes distinct, abstain without valid ask. No real money.

## Data-join amendment — 2026-11-28, before model scoring

The initial expectation that payout evidence would be in the following day's
archive was wrong. The official daily-price archive sample shows contracts
expiring Nov 27 in `daily_prices_20261127.csv`, with their same-day
`settlement_price` values (YES/NO 1.00/0.00). Use the archive whose `date`
matches the contract's local expiry date strictly as payout evidence; never as
a predictor. Add Nov 23 to the download range so the first locked test date is
covered. Nov 28 returned HTTP 404; this is recorded in the inventory and does
not invalidate Nov 27 contracts, whose event-day archive is available. The
locked partitions, 12:30 CT mark cutoff, 30-minute age limit, and late-print
quarantine are unchanged.


## Verification addendum — 2026-11-29

The five candidate RTMA points passed 60/60 exact rounded-value parity checks across the twelve dates Nov 16–27. Public broker contract-detail pages also reproduce the same grid identifiers and centers for all five cities; the CFTC-filed terms explicitly include New York. The exchange's own location-list/Resolution Display artifact is still not archived, so this is strong research-grade corroboration rather than a claim that the official registry file was obtained. See `grid-point-corroboration.md` and `results/C022/guidance/rtma-grid-parity.csv`.

The HRRR 12Z+7 forecast was decoded for all five points and scored with the frozen train/calibration partitions. This remains exploratory because the five-day test cohort was already inspected. The next approved step is a manual, target-blind 30-day prospective ledger at 13:00 CT; no backdated Nov 28 forecast and no actual orders. Current status: `STATUS.md`.
