# C022 historical market availability closeout — 2026-12-01

Source: [unfiltered prefixes](../../results/C022/precipitation-prefix-audit/prefixes.csv), 30 checksum-matched archives Nov16–30, CI 46742960828. 917 prefixes. Counts are distinct event_contract identifiers per prefix and raw matched-pair rows, not unique fills, volume, liquidity or executable prices.

| Family | Prefixes | Contracts | Pair rows |
|---|---:|---:|---:|
| UH daily high | 24 | 4315 | 79126 |
| UL daily low | 24 | 4353 | 18020 |
| HRU hourly | 6 | 12418 | 10916 |
| WR/WS daily precipitation | 0 | 0 | 0 |
| SH other weather-like identifier, semantics unverified | 9 | 1288 | 1952 |

Daily high/low cover 24 cities; 19 outside original five. Hourly includes DEN in addition to initial cohort, with only three observed archive days. [City ranking](../../results/C022/market-coverage-summary/temperature-city-ranking.csv) is by pair-row count only. Existing five-city temperature experiments are closed as exploratory with no robust economic edge; this new coverage evidence does not change model performance. Houston, Seattle, Austin and Chicago Midway are notable additional data-rich candidates, but neither forecast skill nor exact settlement/grid eligibility is established. Do not refit existing exposed cohorts or treat counts as a recommendation to trade.

Precipitation phases deferred for no verified active historical contract cohort. Cross-domain queue still planning-only: ERCOT, TSA, gasoline, claims, macro require approval before execution. This closeout records evidence and prioritization, not a new forecasting campaign. Suggested next campaign is ERCOT daily peak load, subject to user approval; alternatively approve a bounded new-city temperature cohort with exact regime and independent holdouts. No orders, GPU, account access or automatic monitoring.
