# S02 — Sampled forecast experiment lock

Approved continuation of the proposed 288-cycle pilot. Branch weather-3d-c060. Retain C025 and C060 feasibility unchanged.

## Cohort and inputs

KSEA and KORD, 2023–2025, UTC days 1,4,8,12,16,20,24,28 each month. 36 monthly shards, 8 cycles each, 288 cycles. Each 00 UTC HRRR +6h forecast is valid 06 UTC; forecast origin 12 UTC. Use nominal 12h initialization lag, without claiming historical publication receipt. No future analysis. IEM routine METAR temperature is the independent target. For each nominal hour select latest report in (hour−1h,hour], UTC. Require station inputs at origin minus 0,1,6,12h and all 24 targets at origin plus 1..24h. No future interpolation. Record missing cases and source hashes.

Extract matching 5×5 native-grid patches at 925/850/700/500 hPa for TMP/RH/UGRD/VGRD/HGT, plus surface pressure and 2m temperature. Mask pressure levels where pressure exceeds surface pressure; preserve grid-relative winds. Save compact decoded data with metadata and checksums. Historical publication availability remains unverified.

## Resources

Maximum 170 MiB accepted incoming IP bytes per shard, 36 shards = 6,417,285,120 bytes < 6 GiB. Limit two concurrent acquisition jobs, serial requests within each, no automatic retries. Include station and index requests in quota. Dependencies installed before metering. Run first January 2023 shard as a gate and reuse it. No duplicate acquisition on rerun; failed shards require accounting before any recovery. Save partial evidence and stop on failed quota, identity or decoding checks. Bulk derived shards committed to branch after validation. No GPU or paid compute.

## Fixed comparisons

Train 2023, select regularization using 2024, evaluate frozen choices on 2025. All years have prior C025 exposure; 2025 is a retrospective assessment, not fresh confirmation. Fit separate per-site, per-lead ridge with shared feature transformations learned on 2023 only. A station history + annual sine/cosine; B A + surface 2m center/patch mean and surface pressure center; C A + vertical center fields and above-ground masks; D B + vertical center fields/masks. Compare identical complete origins. Fixed alpha candidates 1,10,100 selected by pooled 2024 MAE per recipe, no refit on 2025. Train-mean impute masked vertical features with explicit indicators. Report equal-site MAE, RMSE, bias, lead/site/season breakdown, persistence and daily climatology controls, paired month-block bootstrap 2000 draws seed42, 95% intervals, coverage and failures. Use 2025 once after freezing choices. No spatial encoder training in this gate; patches retained for later investigation. Stop on incomplete acquisition rather than silently changing cohort.
