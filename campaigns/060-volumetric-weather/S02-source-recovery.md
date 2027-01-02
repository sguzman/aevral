# S02 source recovery

The January pilot [failed](https://github.com/sguzman/aevral/actions/runs/53287259255) with HTTP 429 after 20,755 HTTP bytes, 41,697 accepted ingress bytes, zero quota drops, zero HRRR cycles. Partial evidence retained in results/C060/shards/2023-01. Do not rerun IEM requests.

Use NOAA NCEI Global Hourly annual CSV files as the alternate source of the same airport routine METAR observations. Verify station identity against NOAA isd-history.csv, retain FM-15 reports with TMP quality 1 or 5 and valid temperature, and use the identical latest-report-in-hour rule. This is a source and QC change, so coverage and target parity with C025 are unverified. Stop if identity or quality gates fail. Freeze source hashes, retrieval times and coverage before fitting.

At most six annual CSV files (8 MiB each) plus 4 MiB station inventory; 64 MiB accepted ingress cap for this preparation. Adjust future monthly acquisition cap to 165 MiB each. Including 36 × 165 MiB, 64 MiB preparation, and the failed 41,697-byte pilot, maximum is below 6 GiB. Preserve the original failed pilot. No HRRR downloads in station preparation. No automatic retries.
