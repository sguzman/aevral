# C022 RTMA grid-point corroboration

## Five locked city points

The candidate coordinates in `candidate-grid-points.csv` match the grid-point identifiers and centers printed on public broker contract-detail pages for the hourly ForecastEx products. They also passed 60/60 exact rounded-value parity checks against ForecastEx's official hourly resolution CSVs for Nov 16–27, 2026.

| City | RTMA i,j | Grid center | Contract-detail corroboration |
|---|---:|---|---|
| Las Vegas | 564, 650 | 36.1686°N, 115.1568°W | [HRULAS contract details](https://www.aries.com/markets/hrulas/las-vegas-temperature-at-2-am-ct/hrulas-11272602) |
| Miami | 1870, 169 | 25.7619°N, 80.2126°W | [HRUMIA contract details](https://www.aries.com/markets/hrumia/miami-temperature-at-8-am-ct/hrumia-11282608) |
| Los Angeles | 438, 575 | 34.0532°N, 118.2459°W | [HRULAX contract details](https://www.aries.com/markets/hrulax/los-angeles-temperature-at-11-am-ct/hrulax-11282611) |
| New York City | 2010, 857 | 40.7141°N, 74.0129°W | [CFTC-filed terms](https://www.cftc.gov/filings/ptc/ptc11192656037.pdf) and [HRULGA contract details](https://www.aries.com/markets/hrulga/new-york-city-temperature-at-11-am-ct/hrulga-11282611) |
| San Francisco | 321, 766 | 37.7723°N, 122.4095°W | [HRUSFO contract details](https://www.aries.com/markets/hrusfo/san-francisco-temperature-at-10-am-ct/hrusfo-11232610) |

The four non-New-York links are public broker contract-detail pages, not ForecastEx's own location registry. They reproduce the exchange's contract-specific RTMA grid-point identifiers and centers. The official hourly terms state that the designated location grid point is used; the CFTC-filed example explicitly publishes New York's point.

## Parity evidence

- `results/C022/guidance/rtma-grid-parity.csv`: 60 rows, all `match`.
- Five cities × twelve target dates (Nov 16–27).
- The compared value is the exact ForecastEx hourly resolution value after the terms' Kelvin-to-Fahrenheit conversion and half-away-from-zero rounding.
- `results/C022/guidance/forecast-source-manifest.csv` preserves NOAA index/range URLs and hashes.
- `results/C022/guidance/hrrr-point-forecasts.csv` preserves the point forecasts extracted at the same candidate coordinates.

This is strong empirical and contract-page corroboration for the four candidate points, sufficient for the locked research cohort. It is not a substitute for archiving the exchange's own location-list/Resolution Display artifact; that remains a documentation gap.

## Regime-date caveat

ForecastEx's [Nov 19, 2026 CFTC self-certification](https://www.cftc.gov/filings/ptc/ptc11192656037.pdf) contains the RTMA hourly specification. The earlier [Aug 27, 2026 filing](https://www.cftc.gov/filings/ptc/ptc08272622381.pdf) references Weather Underground. Public contract-detail pages show RTMA contract rules for Nov 23 onward, and the cohort uses Nov 23 as the conservative market-regime boundary. No separate official notice explicitly stating the first effective trading date has been located, so earlier market prices remain excluded from same-regime market evaluation.
