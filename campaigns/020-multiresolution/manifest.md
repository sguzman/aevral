# C020 — Multiresolution temperature forecasting

Authorized 2026-11-28 following C019 closure: test whether older history at progressively coarser resolutions reduces forecast errors across all previously modeled cities. C019 artifacts and results remain frozen. No new atlas locations, macroeconomic data, or architecture tournament.

## Research questions

1. Does coarse historical context improve over the fixed 72-hour MLP on the same forecast origins, at identical training cutoffs and optimization budgets?
2. Does benefit depend on historical reach (14, 91, 364 days), climate/site, season or forecast lead?
3. Does the new point forecast beat each station's existing best reported model, including P13 where available? Report comparisons to previous P13 separately; do not claim a multiresolution P13 fit.

## Station scope

Ten previously modeled airport stations: KSAN, PHNL, LPMA, WSSS, KPHX, SEQM, KORD, NZAA, KLAX and KSEA. The eight C019 stations retain exact frozen snapshots and continuity limitations. C019 screened-but-excluded SPJC, SCAR, VRMM, HKMO remain documented, not fitted under invalid coverage/continuity. No substitutions. KSEA and KLAX use existing immutable 2015–2025 slices from prior caches and source manifests (not a new download unless explicitly approved); common 2015 start makes anchor training comparable. Preserve SEA LegacyExposed and LAX Strict conflict policies, GlobalPilot for C019. Verify all raw file SHA256, C019 ZIP and probe digests, identity and annual interval. Fail closed on unavailable bytes. No 2026 or prospective LAX forecast modification.

## Frozen chronological benchmark

Common training begins 2015-01-01, completed hourly bins from 01:00 UTC. Two retrospective folds: calendar 2024 (train 2015–23) and calendar 2025 (train 2015–24), strict completed labels before cutoff, all 24 labels contained in assessment year. 2024 is a comparative development/replication fold; 2025 is exposed historical evaluation, NOT a fresh holdout. No hyperparameter adjustment after either fold. Same exact baseline matched origins and training examples for all recipes; old-history gaps do not alter eligibility. Require original C019 2025 train/eval counts and identical 2025 targets/baselines; anchor counts measured before fitting. Use existing coverage/continuity decisions. Report failures separately.

## Fixed architecture and representations

All use existing 80-column origin input (72 hourly temperatures, 4 calendar features, origin dew point/altimeter/wind vector), local training-only scaling, 24 direct outputs, one 64-unit tanh hidden layer and the incumbent Dense SGD recipe: seed 42, 30 epochs, learning rate 0.005, same deterministic shuffle order and normalized targets. No architecture search, new model family or hyperparameter sweep.

Older history is disjoint from the 72-hour block: lag zero is the origin bin. Each interval is half-open in integer hourly lags, with all endpoints causal. Summarize each block as observed mean temperature, population standard deviation, and fraction of available finite temperatures. Mean/std present only when at least 75% of nominal block hours have valid observations; otherwise encode zero after training-only centering/scaling (neutral feature, explicit coverage retained). Coverage includes pre-archive and quarantined missing hours in denominator, never fabricates observations. Constant columns scale by 1. Fit feature normalization using training origins only; never touch evaluation labels. Use prefix sums/counts/squares for O(blocks) per origin and check against naive sums; report feature availability. The layout is fixed at 35 older blocks:

- A: 11 consecutive 24-hour blocks at lags [72,336), reaching 14 days.
- B: A plus 11 consecutive 168-hour blocks at lags [336,2184), reaching 91 days.
- C: B plus 13 consecutive 504-hour blocks at lags [2184,8736), reaching 364 days.

Five frozen recipes:
| Recipe | Input width | Parameters | Context |
|---|---:|---:|---|
| base80 | 80 | 6744 | Original incumbent; reproduce prior C019 parity |
| wide-control | 185 | 13464 | Original 80 plus 105 identically zero columns |
| mr14 | 185 | 13464 | A blocks active, all other extra columns exactly zero |
| mr91 | 185 | 13464 | A+B active |
| mr364 | 185 | 13464 | All 35 active |

The wider control and MR variants share width, hidden size, initial weights, random seed, shuffle and optimizer steps. Compare to base80 for practical benefit and wide-control to isolate value of extra inputs at fixed dimensions. This does not isolate every optimization/representation effect; do not claim causal physical mechanism. Zero-padded inactive columns are not fitted. No missing-feature-driven origin exclusion. Training-only standardization is fitted per fold; prefix state must be causally indexed, and future mutation must not alter earlier features or fitted transforms.

## Budget and execution gates

At most 10 stations × 2 folds × 5 recipes = 100 MLP fits, no extra seeds or repeat successes. Max CI parallel 4; per-job bounded timeout, persist metrics and model fingerprints. Stage 1 implements and tests representation and model parity, audits exact sources and locks anchor cohorts. Stage 2 fixed 2024 and 2025 comparison matrix; do not change recipes based on results. May batch per station/year to share verified source loads and base training transforms. No multiresolution ensemble refit in this campaign; P13 comparisons are to existing frozen same-year exports where cohorts match, otherwise labeled descriptive or unavailable. Any ensemble extension or fresh holdout requires separate decision after report.

## Outputs and acceptance

Report all 100 planned outcomes or explicit source/coverage/runtime failures; per station/fold/recipe pooled MAE/RMSE, lead-24 MAE, all leads, quarter MAE and baseline-relative skill; same-origin paired differences vs base80 and wide-control; prior best P13 benchmark comparisons on verified identical 2025 cohorts where possible. Summarize mean/median equal-station relative changes, number improved, no winner claims based on dropping failures, and 2024/2025 consistency. Report model parameter count, feature availability by tier and fit runtime. Independent audit recomputes matched cohort and prediction metrics, tests feature causality and training-only scales. Persist source inventory, config, metrics, checksums, audit logs, final report; bulk model/prediction artifacts retention explicitly stated. Stop once approved bounded scope is complete. No claim of global or prospective accuracy; a fresh period is needed for confirmation.
