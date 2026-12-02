# C023 weather-enhanced retrospective tournament — frozen 2026-12-02

Offline join accepted: 1093/1096 native days, all 26304 point observations and 3288 fields verified against archived manifests. Three spring DST native dates remain excluded. Timestamp exception ledger identifies all three late objects as May 23, 2023, modified July 1, 2023. Exclude that target date from every model on the matched cohort. Do not erase its physical lag value for other dates: native lag publication is separately uncertified.

## Cohort and recipes

Use native daily peaks (revision-unknown, not settlement truth) and joined archived HRRR forecasts. Require all 24 temperatures, all exact physical lags 2/3/7/14, no timestamp exception. No imputation, no target-day actual features. Midnight Central screening uses archive modification metadata, not certified first availability. Train 2023–24, calibrate H1 2025, retrospective evaluation H2 2025, minimum counts 650/160/160. H2 2025 is exposed from previous physical baseline; no confirmatory claims or tuning on its results. All recipes share identical origins, including physical controls. Fit once on training; residual distributions solely from calibration.

Retain six existing physical baseline recipes exactly. Add six frozen ridge recipes, penalty 1 or 10 (sum squared standardized residual loss plus lambda times coefficient norm squared; unpenalized intercept):
- weather_calendar: weekday sin/cos and all 24 city/hour temperature values; add degree terms max(18-C,0), max(C-22,0) for each of the three hourly arithmetic means over eight locations.
- weather_lags: same plus four physical lags.
- weather_aggregate: weekday sin/cos, four physical lags, three hourly arithmetic means and their six degree terms; no individual city features.
All standardization train-only; constant feature scale floor 1e-9. No fitted spatial weights, no weather zone equivalence claim. CPU Rust. Same point and empirical residual CRPS/80% interval metrics as native baseline. Archive matched per-date predictions and coverage. Report paired date-block uncertainty separately after scores, not independent strike inference. No winner selection based on retrospective results.

## Fresh evaluation

Keep 2026 outcomes entirely out of this implementation and scoring. A future strictly prospective physical test would start only after model selection and freeze, with predictions durably timestamped before outcomes, and cover at least 180 eligible consecutive-date opportunities (report missing dates and seasonal limitations). No assumption that existing 2026 archived native outcomes are untouched by related display investigations. No prospective market claim until market permission, point-in-time price availability and settlement identity separately pass. If these are unavailable, report physical forecasting only; no orders, GPU or market requests.
