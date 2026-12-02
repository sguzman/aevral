# C023 native-load baseline tournament — frozen 2026-12-01 CT

Annual normalization CI 46783744164 and Rust 46783744153 passed: 1396 days, 33507 hours, 64 overlap days, zero within 0.05 MW. Mean absolute peak discrepancy 102.690 MW, signed native-minus-display mean 78.814 MW, maximum absolute 317.886 MW. No merge or settlement equivalence. Four spring DST days conservatively quarantined because archives omit HE03 rather than expected HE02; preserve existing corpus, do not relax gate after inspecting values. Annual workbook rows include blanks; validated count is authoritative.

Freeze same six recipes as initial baseline-lock.md (lag2, lag7, lag mean, weekday lag2, ridge1, ridge10), same calendar-exact common lags and empirical residual calibration. This is a transfer benchmark to a distinct physical target, not a new fitted model selection based on this cohort. Train Jan2023–Dec2024, calibrate Jan–Jun2025, holdout Jul–Dec2025. 2026 entirely reserved from scoring and fitting; previous 2026 display experiments exposed. No claims of prospective vintage integrity, market prices or profitability. Minimum eligible origins 650/160/160. Frozen inputs:
```
14d33142e8af080cb9b76d14baf7076d0a82fab86f7ae71a66d2c5b9eb7c01be  ./coverage.csv
78ddaac10d6d59fc8c528f9600c441d59a8f068dbab32a8071e33e6eff1647cc  ./daily.csv
fd55810d0b8fce5ab9a2aa6709d4aeb0a2fcff722088b5cad9cbc60a05012cf4  ./hourly.csv
69ffc4134bd0d9fe98d3a7393c2cf41f838fac114a3ffd2f7b997585e8b392cb  ./issues.csv
68535cc6004c68350eed0a4d9a3c6688e07d2bde2bb5f72e765fc2ffd55f4e18  ./overlap.csv
2d1b78794f2430679fc10a6efa0279908bb04407348674f33dd1a90a42264a3c  ./run.log
25a6cbb86b6ed3d9a76fad2df8eef903db50b32d282981a3a4159bfe051ed9c4  ./sources.csv

```
CPU Rust only, no market API. Score same metrics as initial baseline. After acceptance investigate operational forecast vintage availability and weather features independently, before new tournament. Do not select on exposed holdout.

## Execution accepted
CI 46785006256 and Rust 46785006317 passed. 707/176/184 origins. Weekday lag2 MAE 3194.407623 MW, WAPE 4.687105%, vs lag2 3786.830939 MW. Ridge1 CRPS 2406.374024 MW; intervals overcover (91.3% vs nominal 80%). Holdout now exposed; no tuning on it. Next public operator metadata probe NP3-565-CD report 14837, listing and previous-day display, no authenticated access. Verify publication timestamps and complete target-day trajectory before any score. Public metadata does not prove vintage retention. No Kalshi acquisition.

## Operator discovery checkpoint

CI 46786438841 and Rust 46786438849 passed; all three requests HTTP200. Report listing 14837 returned HTML (164759 bytes), not JSON. No vintage availability established. Amend parser to inventory HTML table structure and representative download links, preserve prior result directory via separate output path. No download of forecast documents yet; inspect product identity and publication dates before acquisition. Market gate unchanged.
