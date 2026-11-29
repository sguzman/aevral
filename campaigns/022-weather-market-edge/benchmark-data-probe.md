# C022 benchmark forecast data probe

## HRRR availability for the frozen 13:00 CT target

On 2026-11-28, read-only `HEAD` requests against NOAA's public HRRR S3 archive
found the 12 UTC cycle, forecast hour 7 surface file for every frozen
city-day from Nov 16 through Nov 27. These forecasts target 19 UTC (13:00 CT).
S3 `Last-Modified` metadata for the 12 files is between 12:59:53 and 13:03:34
UTC, more than five hours before the frozen issue cutoff at 18:30 UTC.
`hrrr-availability.csv` records status, byte length, publication metadata,
cutoff margin, and the exact public object URL.

The existing source index for the Nov 27 17 UTC, +2 hour run confirms the
surface GRIB2 product contains `TMP:2 m above ground`. A separate index probe
for the Nov 23 12 UTC, +7 hour object found the same field at GRIB index record
71, offset 45,409,071. NOAA's HRRR description says the CONUS model runs hourly
and integrates the 00/06/12/18 UTC cycles through 36 hours. The 12 UTC +7
forecast is therefore a viable point-in-time source candidate for the 19 UTC
target; it does not use target-hour RTMA observations.

This verifies archive presence and nominal publication time, not the decoded
city values. HRRR is not yet scored. The exact ForecastEx grid-point mappings
for Las Vegas, Miami, Los Angeles, and San Francisco remain unverified against
an official registry; third-party candidate centers are listed below for
cross-checking. The official terms include New York's example. The official
CFTC product record shows certification
on Nov 19, 2026, and its attached self-certification filing contains the NOAA
RTMA contract terms. The filing is archived as
`results/C022/source/hourly-temp-cftc-20261119.pdf` (SHA256
`2aeba75aa106c162def117e6ac777128bdf62dd30eaa35b913509044413b923e`). This
confirms the updated contract specification, but not the exact first trading
date; Nov 23 remains the observed regime boundary used by the locked cohort.
The Nov 23 HRRR field index is now archived and hashed. An indexed 1.16 MB
GRIB2 range was decoded successfully with ecCodes. Separately, the indexed
Nov 23 RTMA field was decoded and all five candidate NDFD points matched the
official 19Z rounded resolution values exactly. Per-city RTMA parity, HRRR
point forecasts, and the byte-range/hash provenance are archived under
`results/C022/source/*20261123.csv`. This is one date only; the four
third-party points remain provisional until a multi-date parity check passes.
No HRRR value enters the current carousel or any market probability. The new
`.github/workflows/c022-guidance.yml` rechecks HRRR metadata and performs the
12-date range acquisition/parity gate in GitHub Actions; it has not run there
yet.

## Candidate location centers for grid validation

The following centers are published by a third-party RTMA dashboard that
identifies the points as ForecastEx's. They are candidates only; the New York
point also appears in the CFTC-filed terms. The other four must be checked
against official hourly resolution values before use. Their coordinates
support HRRR nearest-grid extraction, while the NDFD `i,j` values identify
candidate RTMA cells.

| City | Candidate RTMA `i,j` | Center | Source | Status |
|---|---:|---|---|---|
| Las Vegas | 564, 650 | 36.1686 N, 115.1568 W | [Wethr city dashboard](https://www.wethr.net/rtma/las-vegas) | third-party candidate |
| Miami | 1870, 169 | 25.7619 N, 80.2126 W | [Wethr city dashboard](https://www.wethr.net/rtma/miami) | third-party candidate |
| Los Angeles | 438, 575 | 34.0532 N, 118.2459 W | [Wethr city dashboard](https://www.wethr.net/rtma/losangeles) | third-party candidate |
| New York City | 2010, 857 | 40.7141 N, 74.0129 W | CFTC-filed terms | official |
| San Francisco | 321, 766 | 37.7723 N, 122.4095 W | [Wethr city dashboard](https://www.wethr.net/rtma/sanfrancisco) | third-party candidate |

Sources: NOAA HRRR [technical description](https://nomads.ncep.noaa.gov/get_ds_descr.php?file=HRRR_txt.html)
and NOAA's [Hourly Temperature Terms](https://data.forecastex.com/regulatory/HourlyTempTermsandConditions.pdf), plus the
official [CFTC product filing](https://www.cftc.gov/filings/ptc/ptc11192656037.pdf).
