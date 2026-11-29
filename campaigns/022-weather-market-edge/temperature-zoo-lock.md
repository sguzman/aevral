# C022 temperature-only zoo, frozen initial recipes

Implemented after complete 28-day historical RTMA acquisition, before examining model scores. The source corpus/partitions are frozen in [rtma-history-lock.md](rtma-history-lock.md). [Acquisition CI 46213164549](https://github.com/sguzman/aevral/actions/runs/46213164549) passed all four shards and union verification: 672 distinct NOAA hourly fields, 3,360 city-hour rows.

## Model recipes
One local fit per city. At target minus 30 minutes, find latest available prior analysis and require 72 consecutive hourly temperature fields, all published by cutoff; require target minus 24h observation too. Use raw temperatures in F for features and official rounded F targets. All recipes use identical eligibility. Predict residual relative to latest available temperature. Ridge/MLP features: last n temperatures centered on latest, divided by 10, latest/100, target CT hour sine/cosine with explicit 2026 DST boundary, actual gap in hours, intercept. Ridge penalty 5 except intercept. No data-dependent scaling or hyperparameter optimization. Training rows whose labels are not available by first calibration cutoff excluded; calibration labels similarly gated before test. Calibration empirical residuals pooled over hours *within city/model*, not across cities. Draws are rounded to whole F; point is draw mean, score CRPS and central 80% interval coverage. No tune on assessment.

| Recipe | Definition |
|---|---|
| persistence | latest available raw temperature |
| daily | same UTC hour previous day |
| trend3/trend6 | linear extrapolation from latest 3/6 values |
| ridge8/ridge24/ridge72 | regularized residual regression |
| mlp24 | actual existing aevral::Mlp, 29 inputs, hidden16, single residual output, seed42, 40 chronological epochs, SGD .005 |
| dense72 | existing aevral::dense::Dense, 77-24-12-1, seed42, 40 epochs, Adam .001 |

These are **adapted** one-target versions using existing Rust neural primitives, not the original airport P13 artifact or full zoo. Other architectures need compatible input/target adapters. Frozen test dates Nov10–15 UTC. Secondary evaluation: Nov23–26 CT existing exposed same-regime payout-verified market marks; physical model fit and calibration end before the market cohort, use actual official publication times and contiguous history (not assumed NOAA proxy availability), no retraining or selection from these market scores. Compare nine standalone models, 27 predeclared 10/25/50% linear pools, market-only. Event means, no executable positions. Differences in source availability between the older NOAA physical cohort and official exchange cohort documented. This is historical exploration not independent proof of an edge.

[Implementation](../../src/bin/c022_temperature_zoo.rs), commit a15b6b89e698d754311d40dd990f189642749bbf; [aggregation](score-temperature-zoo.py), commit c60137c9cf3548274280183bb318ebca555e3438; [CI workflow](../../.github/workflows/c022-temperature-zoo.yml), commit 74e576f2ad51c8eb4179b630cbcd14d62891d06e; [first run 46213521310](https://github.com/sguzman/aevral/actions/runs/46213521310). Queued at launch, do not claim scores before verified. Results expected under results/C022/temperature-zoo. No real money/orders or recurring jobs. Next inspect CI, validate cohort and scores; investigate other model families and richer exact-grid covariates without changing these frozen results.

## V1 verified results (2026-11-28 CT)

[Run 46213521310](https://github.com/sguzman/aevral/actions/runs/46213521310) succeeded (Rust adapter tests, build, fit, scoring and evidence persistence). [Results](../../results/C022/temperature-zoo/). All five cities: 334 train, 119 calibration, 144 assessment targets; 6,480 physical predictions and 997 historical market contracts across 336 city-hour-date events, all common across nine variants. No executable positions.

| City | Best physical model | MAE F | CRPS F | Market Brier | Best blended Brier | Blend |
|---|---|---:|---:|---:|---:|---|
| NYC | ridge72 | .99404762 | .69497211 | .09319281 | .09250908 | trend6 10% |
| Las Vegas | ridge72 | 1.25420168 | .87374361 | .13402219 | .12367709 | daily 50% |
| SF | ridge24 | 1.38783847 | 1.01435182 | .13558803 | .13549988 | ridge72 10% |
| LA | ridge72 | 1.39781746 | .98648528 | .12388607 | .12600931 | daily 10% |
| Miami | ridge24 | 1.40505369 | .99348416 | .13802166 | .13800024 | trend3 10% |

All physical winners ridge; SF no longer lowest MAE on this distinct six-day historical cohort with conservative NOAA availability. The 50% Las Vegas previous-day blend reduces Brier 7.72%, log loss .40641413 vs market .43931268 (206 contracts, 65 events, only four dates). Post-hoc subgroup/weight selection; exploratory only. Overall market .12463945/.40973495 beats all V1 alternatives; best alternative daily 10% .12591123/.41334382. No profit or fill evidence.

## V2 expanded temporal architecture screen

After viewing V1, freeze six additional recipes for the **exposed** physical and market cohorts; this is no longer an untouched holdout. Reuse original Rust recurrent (RNN/GRU/LSTM), temporal (CNN/TCN), attention implementations, with a new 80-feature temperature-only schema: 72 values relative to latest divided by 10, latest/100, origin CT sine/cosine (explicit DST), weekly UTC sine/cosine, 24h/6h/1h origin-relative temperature differences divided by 10. No invented weather covariates. Actual 24-hour label vectors, normalized residuals relative to latest, only where all labels published before first calibration cutoff. Deduplicate origins. Six models seed42, 20 chronological epochs, Adam .001; recurrent and conv patch 6, original C009 constructors; attention original constructor. Infer the appropriate output index based on actual target-origin gap. Retain nine V1 recipes unchanged, same common physical/market evaluation and city-specific calibration. V2 15 standalone, 45 fixed pools, market-only; new directory. [Source](../../src/bin/c022_temperature_zoo_v2.rs) commit 4d87ef38b6effcc27af7fe9cc50a4cced0c6e9a4; [scorer](score-temperature-zoo-v2.py) commit 03a1c0aa446aa495cdba453507a3e7e727eea12a; [workflow](../../.github/workflows/c022-temperature-zoo-v2.yml) commit db8e56e02cc1cee02288efcab623264f7756ef98; [run 46214327673](https://github.com/sguzman/aevral/actions/runs/46214327673) queued at launch. Inspect results, verify V1 parity, assess robustness by date blocks. P13 and other covariate-dependent recipes still require compatible data or a properly defined adaptation. No actual trades, no scheduled chat continuation.

## Date-block sensitivity and additional historical check

The V1 selected city blends were recomputed from the archived 8,973 contract/model probability rows (blob 05446fce6152adeddad9de3116824d44127089c2). [Date-block results](../../results/C022/temperature-zoo-robustness/date-blocks.csv), commit f73bd2b0d7f64c8eddf9aad0250d3dee55361ff1, persisted and read back. For each city use the V1 best non-market blend fixed as previously reported; first average Brier within event then across events. Report each CT date and each leave-one-date-out subset, no re-selection or refit. This is sensitivity on exposed data, not cross-validation or independent evidence.

Las Vegas daily 50%: event-mean Brier market vs blend Nov23 .24624762/.12444319 (7 events,11 contracts), Nov24 .15962108/.15865905 (17,36), Nov25 .13133214/.13336993 (21,59), Nov26 .07580877/.08349681 (20,100). Omitting Nov23 reverses the overall result: market-minus-blend Brier -0.00310689. All four previously positive city candidates reverse on at least one date omission. LA is negative on every omission. Keep all cities; do not promote Vegas or any city as proven edge. No new profit claim.

Additional chronological check: use November 27 CT, excluding the already examined 13CT market targets from scoring; other hours not previously scored in the zoo. This is a single additional historical date, not a definitive independent validation. Preserve V1 model weights/recipes by deterministic rerun, verify physical predictions and calibration residual files byte-identical to V1. Acquire checksum-matched Nov22–27 pair archives, newly fingerprint Nov28 pair archive, checksum-matched Nov27–28 daily price archives. Same mark-age, cutoff, two-side binary payout and label checks as V2 market screen; verify known 13CT parity then exclude it. Missing temperature/payout remains excluded, including unavailable east-coast boundary hours. Score all nine fixed V1 models/pools, specifically inspect the already selected city candidates without retuning. [Matcher](match-nov27.py), commit 6c00a7974db3ee14f3746fc6bbd2bb0630d0f4cf; [workflow](../../.github/workflows/c022-nov27-check.yml), commit 6787970c853a073b240b9c7c4c72ec815afab712; [run 46214728011](https://github.com/sguzman/aevral/actions/runs/46214728011). Both this job and expanded temporal zoo run 46214327673 still queued at last check, as are several independent Rust checks. No verified result from either new run yet; next inspect results or runner queue before launching more jobs. No scheduled continuation or actual trades.

## November 27 check and price-proxy sensitivity — verified 2026-11-28 CT

Run [46214728011](https://github.com/sguzman/aevral/actions/runs/46214728011) passed, including byte-identical V1 physical predictions and calibration residuals. [Archive](../../results/C022/nov27-check/): 438 observed contracts, 419 payout-verified, 374 lead-30 marks including 24 previously scored 13CT contracts; exclude 13CT, leaving 350 contracts / 91 events. The exact 13CT reference check passed (31 marks across leads / 25 outcomes). Zero executable positions.

| City | Market Brier | Previously fixed candidate Brier | Market log loss | Candidate log loss |
|---|---:|---:|---:|---:|
| Las Vegas | .12065731 | .10056370 | .40538355 | .33994503 |
| LA | .19094269 | .18418215 | .55434865 | .54149750 |
| Miami | .14065185 | .13928625 | .45230319 | .45043234 |
| SF | .10324251 | .10225679 | .36060070 | .36087034 |
| NYC | .13336458 | .13431311 | .42887934 | .42932411 |

Vegas daily 50% blend improved Brier 16.65% on 89 contracts / 17 events in this additional single date. Earlier four-date sensitivity remains fragile; no proven edge.

[Price-proxy script](proxy-sensitivity.mjs), commit 34ae2e23e56e20b48a2029fad2a26e92c21f96c8; [summary](../../results/C022/temperature-zoo-robustness/proxy-summary.csv), commit bdbf00bb9df9f5d8cc1e5e2cf3c8eae357028831; [signal ledger](../../results/C022/temperature-zoo-robustness/proxy-signals.csv), commit fd52b61fc65c9bb75721f90a36d92f613cdc1bde. Numerical core executed in JS and archived files read back exactly; standalone CLI not separately tested. Frozen V1 city blends only, one unit maximum per city-hour event, highest modeled net EV, deterministic tie-break, historical transaction mark as hypothetical price (NOT independent ask or simulated fill), fee 0/2 cents, threshold 5/10 cents net modeled EV. Compare exposed Nov23–26 separately from Nov27 non13. Primary 2c/5c sensitivity Vegas +3.95 on 60 signals exposed, +2.22 on 14 signals additional date; NYC +.64 on 10 and +1.58 on 2; SF +.37 on 4 and -.08 on 1; Miami +.07 on 5 and -.77 on 4; LA -.93 on 10 and -.56 on 9. These hypothetical mark-based values are non-executable, neither observed profit nor forecasts of returns. Signals on different hours are correlated. Model cutoff can be later than an individual stale mark; no execution claim. No actual positions.

Next inspect pending V2 run 46214327673 and verify parity. Retain fixed Vegas candidate for additional independent historical/prospective evidence if available, not as a trading recommendation. No extra jobs launched in this checkpoint.

## V2 expanded temporal zoo — verified

[CI 46214327673](https://github.com/sguzman/aevral/actions/runs/46214327673) completed successfully. [V2 numerical archive](../../results/C022/temperature-zoo-v2/): 10,800 physical predictions, 997 market contracts, 336 events, 15 models and 61 recipes, zero executable positions. Independently fetched and compared all V1 aggregate rows by keys: exact equality of 45 physical metrics and 4,403 market metrics, no differences. This is aggregate parity, not a byte-level audit of all raw prediction rows.

| City | Best MAE model | MAE F | Best new architecture MAE F |
|---|---|---:|---:|
| NYC | rnn72 | .98902894 | .98902894 (rnn72) |
| Las Vegas | ridge72 | 1.25420168 | 1.84949813 (tcn72) |
| SF | rnn72 | 1.38246965 | 1.38246965 (rnn72) |
| LA | ridge72 | 1.39781746 | 1.48669468 (rnn72) |
| Miami | ridge24 | 1.40505369 | 1.43329832 (lstm72) |

RNN improves MAE slightly on exposed physical test in NYC and SF; ridge still better CRPS in NYC (.69497211 vs .70513401). Miami RNN CRPS .98558296 and SF GRU CRPS 1.00306054 are improvements over respective V1 best CRPS. No additional temporal model improves the existing best city-level market recipes; overall market still .12463945 vs best non-market .12591123 (daily 10%). Vegas 50% daily candidate remains strongest exploratory market result. No independent proof of financial edge.

## V3 adapted P13 residual-tree experiment

Source inspection establishes that original C015/P13 LocalRidge requires exactly 32,768 reference training rows (src/features/tournament/local.rs); LightGBM member also uses fixed final subset. Original station covariate schema and original four I/L/R/M members cannot be faithfully fit on this 28-day temperature-only corpus. Do not claim deployment P13 reproduced.

V3 uses the **actual unchanged P13 residual-tree implementation** with four alternate V2 trained members (RNN/GRU/LSTM/TCN, selected after V2 results, so exploratory). Retain V2 fit recipes and calibrate on unique calibration origins >= CAL, complete 24-hour targets with publication <= TEST-1800, no future labels. Convert Unix seconds to UTC minutes since 2000 for P13; model fit cutoff CAL, calibrator cutoff TEST. Preserve calibration member/target rows and per-city serialized calibrators, check exact serialization reload parity. Expected ~95 calibration origins per city; frozen tree split requires >=256 origins per lead, minimum 128 per child. Therefore no splits possible in this corpus: test is a lead-specific empirical residual ensemble using the exact P13 calibrator, **not a test of its conditional tree advantage**. Keep original V2 15 recipes unchanged; add p13_temporal_adapted, same exposed physical/market cohorts, 65 comparison recipes. Source [V3 binary](../../src/bin/c022_temperature_zoo_v3.rs) 436003cd4fbab8aad948d6558725ec3062f8690c; [scorer](score-temperature-zoo-v3.py) e98070a61a252edce4eb839a222b1b29f4d15b2b; [CI workflow](../../.github/workflows/c022-temperature-zoo-v3.yml) 42a7f228bc5f43576a7b9a8c339a5d183d7e7518; [run 46217844800](https://github.com/sguzman/aevral/actions/runs/46217844800) queued. Next verify run and previous metric parity; then review whether longer exact-grid covariate history, point-in-time HRRR, or simpler alternative statistical families are the highest-value next experiment. No claim of new P13 results until run verified. No trades, no scheduled jobs.

## V3 adapted P13 — verified

[CI 46217844800](https://github.com/sguzman/aevral/actions/runs/46217844800) passed all steps; [numerical archive](../../results/C022/temperature-zoo-v3/) persisted. 11,520 physical predictions, 997 matched market contracts, 16 models, 65 recipes; zero executable positions. All 7,334 V2 aggregate metric rows exactly match by key (75 physical, 7,259 market). Each city has 95 unique complete calibration origins, insufficient for conditional splits. Serialized calibrator round-trip parity passed in CI. V3 is the adapted temporal ensemble, not original P13.

| City | Adapted P13 MAE F | CRPS F | Best prior MAE F |
|---|---:|---:|---:|
| NYC | .95573793 | .68276834 | .98902894 |
| SF | 1.29257856 | .93296673 | 1.38246965 |
| Vegas | 1.95742144 | 1.41933009 | 1.25420168 |
| LA | 1.61847643 | 1.17604567 | 1.39781746 |
| Miami | 1.52953143 | 1.03192205 | 1.40505369 |

Adapted P13 wins both MAE and CRPS for NYC/SF, but fails market comparison in every city. Overall standalone Brier .24458010 vs market .12463945; best adapted blend (10%) .12830115. All previous market winners unchanged. The historical physical/market scores are exposed, not independent validation.

## All-hour short-range guidance acquisition

Next highest-value experiment chosen: add meteorological forecast information rather than further optimizing temperature-only architecture on the same exposed dates. [Acquisition](acquire-hourly-hrrr.py) commit 1ae919a7ac6fcf944a6d04224f75e1228af8240c; [workflow](../../.github/workflows/c022-hourly-hrrr.yml) commit 3cecd230b193786932d8349d589fc19bbda6f1bd; [run 46218167631](https://github.com/sguzman/aevral/actions/runs/46218167631) queued. Fixed three-hour HRRR forecast (cycle target minus 3h; do not select ex post), hourly across Nov17–27 CT, four shards, 264 forecast fields / 1,320 point values targeted. Verify exact source/valid time, nearest-point distance, range hashes, archive metadata and publication eligibility <= target minus 30 minutes. NOAA Last-Modified proxy, not guaranteed original release timestamp. Existing candidate point caveat retained. No scores until verified. Planned calibration: train Nov17–19, calibrate Nov20–22, assessment Nov23–26 exposed and Nov27 non13 separately. Compare uncorrected guidance plus prior-only residual correction, model/market blends, and matched cohort of frozen V3; require all source publications <= cutoff and report price-timestamp alignment. Exclude missing labels or late guidance, disclose coverage. No new recurring jobs or real-money trades.

### Guidance scoring implementation and first shard verification

Calibration shard of [46218167631](https://github.com/sguzman/aevral/actions/runs/46218167631) passed: 72 forecast fields / 360 nearest-grid point values, all archive-published before target minus 30 minutes. [Persisted calibration shard](../../results/C022/hourly-hrrr/calibration/) fetched; forecasts blob 404079c0b521776961876855555b1cc09b98b57f. Other three acquisition shards were queued at last check. Combined verification remains pending.

[Scoring implementation](score-hourly-hrrr.py), commit 8817e5fcb7f26ac5eff3d3f2903c464c13863441, freezes eight recipes before viewing scores: persistence, prior-day, 3-observation trend, raw HRRR with centered empirical calibration residuals, training city-bias HRRR with centered calibration residuals, half/full latest observed HRRR error correction, and regularized residual ridge (fixed penalty 5, intercept unpenalized). Ridge features: recent HRRR error, latest/trend/daily minus current forecast, CT hour sin/cos, fixed temperature scaling. Fit Nov17–19 CT with labels published by first calibration cutoff, calibrate Nov20–22 with labels published by first assessment cutoff; require minimum 48 rows per city per split. Same common causal predictor/label cohort across guidance recipes; missing or late data explicitly excluded. Score Nov23–26 and Nov27 separately, excluding already examined Nov27 13CT from market comparisons. The physical assessment includes all available Nov27 hours (not restricted to market subset). Join archived 16-model V3 market forecasts for Nov23–26 and original nine V1 forecasts for Nov27; no assumption of V3 Nov27 forecasts. Compare standalone and fixed 10/25/50% pools against identical market marks, report event-weighted Brier/logloss, plus contemporaneous max-feature-publication and 15-minute mark age subsets. No profit/execution claim.

[Dependent scoring workflow](../../.github/workflows/c022-score-hourly-hrrr.yml), commit 0a57ba5f35d540b3cb5b20f45dd9b331772d954f, runs only after successful completion of the specific acquisition workflow (or manual dispatch). Checks all persisted input manifests and stores outputs in results/C022/hourly-hrrr-score. Newly written scorer has not yet executed; next verify acquisition and score run, then assess the guidance results. No recurring workflow schedule; no live orders.

## 2026-11-29 morning — hourly HRRR acquisition and evaluation verified

[Acquisition 46218167631](https://github.com/sguzman/aevral/actions/runs/46218167631): four shards and union verification all passed, 264 fields / 1,320 forecasts. [Scoring 46222794100](https://github.com/sguzman/aevral/actions/runs/46222794100) all steps passed (input evidence verification, evaluation, persisted outputs). [Original archive](../../results/C022/hourly-hrrr-score/). 4,784 physical prediction rows = 598 common targets times eight guidance recipes. Each city 69 training and 71 calibration targets. Assessment Nov23–26 all 480 targets; Nov27 118 targets (two missing eastern-city labels). All 997 exposed +350 additional market contracts matched; zero features published after historical marks; no executable positions. Original market metrics/scores exceed the repository reader's size limit (5.65/18.48 MB).

Independent JS reproduction from the ten source CSVs: [script](reproduce-hourly-hrrr.mjs) commit 777c997c364f200873387cc0256e9dbf5c6f0dab; [compact aggregate metrics](../../results/C022/hourly-hrrr-compact/market.csv) dbdce7fa5712199015cd0aa45d7122933b84c517; [date blocks](../../results/C022/hourly-hrrr-compact/date-blocks.csv) ec85ce8647908ef0273d7196f05d8575d6d75f01. All three read back exactly. Numerical core executed and reproduced ALL 4,784 archived point means and CRPS values exactly (maximum difference zero); original latest feature pub and actual label identities match. Standalone CLI wrapper not separately executed. Compact reproduction evaluates eight new recipes and their pools, market, and previously selected V1 per-city blends; not all V3 recipes (original full CI archive includes them). Reuses prior fixed candidates; numerical scoring is event-weighted. Fee 2c, min 5c net modeled EV, one mark-price hypothetical unit per city-hour; no execution claim.

| City | Best Nov23–26 physical | MAE F | Best Nov27 physical | MAE F |
|---|---|---:|---|---:|
| SF | HRRR ridge | .74383803 | HRRR full recent error | .58333333 |
| LA | HRRR ridge | .86619718 | HRRR half recent error | 1.37441315 |
| Vegas | HRRR ridge | 1.06059272 | HRRR half recent error | 1.06396714 |
| Miami | HRRR ridge | 1.18427230 | HRRR full recent error | 1.87385181 |
| NYC | trend3 | 1.19967723 | persistence | 1.08756889 |

Different physical periods vs V1–V3; no directly paired improvement claim across those periods. NYC raw guidance training bias +6.12346 F warrants grid representativeness investigation if pursuing NYC.

Market: overall new best HRRR ridge 10% blend .12503308/.41078248 vs market .12463945/.40973495; on Nov27 .13644744/.43615162 vs .13720097/.43893512, but negative hypothetical proxy net both periods. City-level selection on exposed Nov23–26 and transfer unchanged to additional Nov27 (already exposed to earlier zoo, not independent future evidence):

| City | Exposed best new recipe | Market Brier | Candidate Brier | Nov27 market | Nov27 same candidate |
|---|---|---:|---:|---:|---:|
| Vegas | daily 25% (official-cohort residuals, not HRRR) | .13402219 | .12371229 | .12065731 | .10745953 |
| LA | HRRR half error 25% | .12388607 | .11606705 | .19094269 | .20008247 |
| Miami | trend3 10% | .13802166 | .13750000 | .14065185 | .13958047 |
| NYC | trend3 10% | .09319281 | .09347386 | .13336458 | .13396973 |
| SF | HRRR bias 25% | .13558803 | .13210069 | .10324251 | .10209722 |

SF bias blend improves Brier and log loss on both periods; 4/5 date wins on Brier; hypothetical mark-based net +.61 (37 signals) and +.72 (10), exposed/additional. On fresh15 subset exposed Brier .16889572 vs market .16721400 (worse), additional .14416139 vs .15637500 (better, only 11 contracts), net +.78/+ .99, 24/2 signals. Keep as exploratory secondary candidate. Vegas prior frozen daily50 remains stronger than new daily25 on all-mark Brier both periods; new daily25 wins 4/5 dates but is a retrospective selection, and loses on Nov27 fresh15 (only seven contracts). No validated edge. Next obtain fresh historical Nov28 (and subsequent eligible dates) exact-settlement/matched-mark evidence if available, evaluate frozen SF HRRR-bias25 and prior Vegas daily50 without retuning, and avoid endless optimization on exposed Nov23–27. Then proceed with daily high/low candidate campaign per opportunity queue. All paper-only, no actual orders; no mandatory 30-day wait.

## November 28 additional historical check — frozen candidates

Before viewing Nov28 results, retain Vegas original V1 daily50 and SF hourly HRRR bias25 (weights on physical probability; balance market). No retuning or replacement with winning hindsight recipes. Nov28 CT all eligible hours (including 13CT, not scored previously); preserve separate cohort. Acquire official city-local Nov28 and boundary Nov29 labels, reject late/ambiguous publication, append without duplicate prior rows. Retrieve Nov22–29 pair archives and Nov28–29 daily prices; prior archives must match Nov27 inventory hashes, fingerprint new archives, exclude missing optional Nov29 files with status recorded. Verify exact binary payout and integer settlement label, strict 30min mark cutoff. Use existing frozen V1 train/cal and verify previous physical predictions/calibration residuals byte-identical. Extend fixed 3h HRRR acquisition one CT day; reapply original train/cal unchanged, verify prior guidance physical rows and fit table exact equality. Compare two fixed candidates with market Brier/logloss and 2c/5c one-unit-per-city-hour hypothetical transaction-price proxy; cutoff, feature-known-at-mark, fresh15, fresh5 sensitivity. No executable positions. Nov28 observed historical, not actual timestamped prospective forecast. [Matcher](match-nov28.py) b55c951db19e62b9522760e4f4aea992187c0f64; [normalization](normalize-nov28.awk) abd7f5af2a3f09ef81325174624fbca569481b0e; [guidance acquisition](acquire-nov28-hrrr.py) 7e67d0dc268d5bf53859dca98ff3efb9bffad7fd; [scorer](score-nov28.py) e237550fc32c19e31b00223785a00ea06219e5ca; [workflow](../../.github/workflows/c022-nov28-check.yml) 2348e59aa41a296e02f6a39475633fc539694673; [run 46274229585](https://github.com/sguzman/aevral/actions/runs/46274229585) in_progress. New scripts not yet verified by execution. Next inspect workflow and frozen-candidates.csv, report missing payouts/data and timing subsets, then move to daily-high/low market discovery as approved. No scheduled chat continuation or real trades.

### Nov28 verification failure and targeted repair

[First run 46274229585](https://github.com/sguzman/aevral/actions/runs/46274229585) failed only at the old-vs-new guidance physical list equality assertion. Acquisition passed (268 observed contracts, 208 verified binary settlements, 273 marks, 146 primary marks, zero late pairs; all 120 new HRRR forecasts available at cutoff). V1 previous physical/residual byte comparisons passed, and guidance evaluation generated 5,760 physical rows and 146 matched market contracts, but no result commit was made because the prior guidance parity gate failed. Failed-run artifact 15315462614 preserved for inspection, not accepted results. Likely cause: newly acquired Nov28 EST local-day files supply missing Miami and NYC Nov27 23 CT target labels (Nov28 05Z), adding 16 historical physical rows across eight recipes; original had 4,784 rows, expected new prior cohort 4,800. Do not remove the added labels from causal feature history. Repair ad23f29138cb4b3c6c14150db061fd397ca4161f verifies every old row exactly by city/target/model identity, requires no omissions or changed values, restricts extra prior rows exclusively to the two expected boundary cities at 05Z, requires exact old fit table equality and persists parity log. Cause remains a hypothesis until the rerun passes. [Repair run 46274772705](https://github.com/sguzman/aevral/actions/runs/46274772705) in_progress. Withhold frozen candidate results until verified. No recipe changes.
