# Immediate edge-discovery checkpoint — 2026-11-28 CT

User correction: prioritize immediate model experimentation and hypothetical predictions over a mandatory 30-day prospective collection period. The 30-day lock remains an optional independent validation protocol, not a prerequisite to discovering and testing new candidates. Paper only; no executable positions.

## Exploratory market-probability correction

Recomputed the four existing physical models (persistence, trend3, trend6, HRRR 12Z+7), each with base and calibrated empirical residual distributions, from the archived observations, marks, outcomes, and HRRR point forecasts. Frozen training Nov 16–19, calibration Nov 20–22; exposed test Nov 23–27. Matched 93 cutoff-eligible contracts across 25 city-days. For each contract, test the linear pool p=(1-w)*market_yes+w*physical_yes, with w=0.10, 0.25, 0.50; also test an equal-weight eight-variant physical ensemble and its three pools. Scores first average within city-day, then across city-days. No extra claims of independence.

| Candidate | Brier | Log loss |
|---|---:|---:|
| Market only | 0.07865114 | 0.29675283 |
| 90% market + 10% trend6 base | 0.07566180 | 0.29021092 |
| 75% market + 25% trend6 base | 0.07568737 | 0.28801104 |
| 75% market + 25% persistence base | 0.07624385 | 0.28876552 |
| Physical eight-variant ensemble alone | 0.13228759 | 0.42357439 |

The best pooled candidate reduces Brier by about 3.8%. This is a post-hoc candidate, not a validated edge or executable profit. The market input is a paired last-trade mark, not an ask. No actual orders or money.

Exploratory city-specific minima (selected after inspecting same five dates):
- Las Vegas: market 0.08584571; 50% persistence base pool 0.04817304.
- Miami: market 0.09349467; 25% trend3 base pool 0.08740242.
- Los Angeles: market 0.10515800; 25% persistence base pool 0.08945450.
- New York: market 0.05411600; no tested improvement.
- San Francisco: market 0.05464133; 50% trend6 base pool 0.04192367; standalone trend6 base 0.04526667.

## Next
Prioritize immediate bounded experiments: verify the pool calculations in a reproducible repository script; test market calibration, recent HRRR guidance and physical-model residual corrections, and assess uncertainty and hypothetical proxy P&L on appropriately separated data. Obtain additional matching historical data if available and label exposed cohorts as exploratory. Produce new timestamped forecasts whenever an eligible target and point-in-time inputs are available, without waiting for a 30-day report. The Nov 28 13:00 CT cutoff has already passed; do not retrospectively label a forecast as live. Do not claim profit or execution from marks.
