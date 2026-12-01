# Cross-domain market opportunity queue — 2026-11-28 CT

User direction: immediate paper-only edge discovery using Aevral's model zoo, expanding beyond climate. Historical backtesting and new timestamped predictions take priority over a mandatory prospective collection period. This is a research queue, not authorization for actual orders or an assertion of an edge.

## Prioritized discovery queue

| Priority | Family | Candidate target | Market evidence | Aevral connection |
|---|---|---|---|---|
| 1 | Daily temperature | Honolulu daily high/low | Historical Robinhood Honolulu high, Jan 28 2026; ForecastEx historical daily high/low | C019 PHNL P13 MAE 0.668764 C (hourly forecast, not daily-high MAE) |
| 2 | Electricity | ERCOT daily peak hourly total system load | Kalshi KXTXERCOTPEAKD | C021 residual ridge L02 and broader model zoo; retrain against ERCOT target and benchmark operator |
| 3 | Temperature | Other C019 predictable stations with matching contract histories | Robinhood/ForecastEx, Kalshi, Polymarket weather listings | C019 station atlas; C018 LAX; C022 |
| 4 | Travel | Daily nationwide TSA passenger screenings | Kalshi KXTSAD; weekly KXTSAW | Calendar, seasonal, autoregressive baselines and model zoo |
| 5 | Gasoline | AAA national regular gasoline average, daily/weekly | Kalshi AAA gas markets | Smooth time series, oil/wholesale covariates; verify historical AAA data access |
| 6 | Labor | Weekly initial and continuing claims | Kalshi KXJOBLESSCLAIMS, KXCONTCLAIMS | Seasonal/econometric and ML methods; first-release vintages |
| 7 | Macro | CPI, PCE, payrolls, unemployment, GDP | Kalshi economics listings | Lower event frequency; harder to assess quickly |

## Evidence links

- Honolulu historical Robinhood: https://robinhood.com/us/en/prediction-markets/climate/events/honolulu-daily-temperature-high-january-28-2026-jan-28-2026/
- Honolulu historical ForecastEx context: https://weather.weatherclimatehumansystems.org/honolulu-phnl.html
- ERCOT: https://kalshi.com/markets/kxtxercotpeakd/texas-ercot-peak-electricity-demand
- TSA: https://kalshi.com/markets/kxtsad/daily-tsa-passenger-screenings/kxtsad-26nov28
- Gasoline: https://kalshi.com/economics/gas-price-predictions
- Initial claims: https://kalshi.com/markets/kxjoblessclaims/weekly-initial-jobless-claims/kxjoblessclaims-26dec03
- Kalshi data: https://institutional.kalshi.com/data

## Research gates

First confirm contract series, exact settlement definition, source data rights/availability, historical market coverage, and chronological information availability. Honolulu is historically verified but current availability and station/settlement equivalence are not established. Do not assume airport temperatures match a contract using a grid point.

Build matched event/horizon datasets; evaluate simple baselines and existing model zoo, including P13 where suitable, with probabilistic calibration on training/validation only. Compare standalone models and pre-specified market-correction ensembles against same-timestamp market probabilities. Use Brier/log loss, calibration, coverage, and non-executable price sensitivity after fees where supported. Lower physical MAE is not a guarantee of lower probabilistic loss or positive net returns. Separate event-level dependence and exposed exploratory cohorts from untouched tests. Reject weak candidates quickly; no mandatory 30-day waiting period for exploration. No actual money, positions, orders, or simulated fill claims from transaction marks.

Next suggested execution: inventory Honolulu daily high/low archives and ERCOT series history; continue existing C022 immediate experiments without rewriting frozen results. No new campaign execution or scheduled task was launched by this queue.

## 2026-11-28 CT — desktop market inventory and city/hour screening

User approved durable planning for cross-domain opportunities, not automatic trading or scheduled execution. Preserve C022 as active research; no mandatory 30-day wait before further historical discovery.

### Market availability

Robinhood public desktop catalog, checked Nov 28:
- Hourly: https://robinhood.com/us/en/prediction-markets/climate/hourly-temperature/ — five cities (San Francisco, Los Angeles, Las Vegas, Miami, New York); multiple hourly targets, seven strikes per event. User screenshot specifically shows 8 PM CT on Nov 28, all five first displayed percentages 0%; screenshot is neither an executable quote nor an independently timestamped price record.
- Daily highs: https://robinhood.com/us/en/prediction-markets/climate/daily-high-temperature/ — 22 visible cities on Nov 28, including the five hourly cities plus Phoenix, Seattle, Chicago, and others.
- Daily lows: https://robinhood.com/us/en/prediction-markets/climate/daily-low-temperature/ — additional pure temperature targets.
- Honolulu: historical Robinhood contracts confirmed Jan 28–Feb 6, 2026; absent from checked Nov 28 daily high/low lists. Current active market not confirmed. Archive-first candidate; do not assume available to trade.
- Desktop support: https://robinhood.com/us/en/support/articles/trading-event-contracts/ states markets are viewable on web and trading is mobile-only.
- Alternative research sources: https://help.kalshi.com/en/articles/13823837-weather-markets and https://minutetemp.com/kalshi ; verify exact venue-specific rules. Phoenix daily high/low aligns geographically with C019 KPHX, subject to settlement match. Seattle and Los Angeles have previously trained Aevral models; Chicago settlement station must be checked (KORD model may not match KMDW market).
- Singapore daily-high event Nov 29 verified at https://polymarket.com/event/highest-temperature-in-singapore-on-november-29-2026/highest-temperature-in-singapore-on-november-29-2026-30c ; C019 WSSS MLP pooled hourly MAE 0.979522 C. Verify settlement station, daily target and historical data; public research only, no assumption of account/region access.
- ForecastEx rules changed in November; archive prior and new regimes separately. Market catalog sources are discovery evidence, not real-time book or executable ask evidence.

### Empirical screening: existing five hourly cities

13:00 CT, best observed predictive-mean MAE across eight existing C022 variants (Nov 23–27, five test city-days each): SF 0.40 F calibrated persistence; LA 0.67 F calibrated HRRR; NYC 0.72 F trend3 base; Las Vegas 1.47 F calibrated HRRR; Miami 1.80 F persistence base. Source: results/C022/cohort/carousel/predictions.csv and results/C022/guidance/hrrr-score/test-predictions.csv. Post-hoc minima, not fresh holdout.

20:00 CT exploratory physical-only computation performed in chat using archived results/C022/cohort/observations.csv (blob 4a7718852778491d2ab2ab706a497b7e7ab762ed). Target 02:00 UTC next date, local-date rows, publication <= target minus 1800 s and valid time < target; six or more observations required. Fit line using latest 3 or 6 eligible rounded-F observations, or persistence. Frozen train Nov 16–19 (20 city-days), calibration Nov 20–22 (15), test Nov 23–27 (25). Pool training residuals per model across cities; base draws round-away(point+residual), calibrated draws round-away(point+residual-mean(train residual)+mean(cal residual)); score mean absolute error of draw means, per city, five dates. Six variants tested. Results (F):

| City | persistence base/cal | trend3 base/cal | trend6 base/cal |
|---|---|---|---|
| NYC | 2.03 / 2.03 | 1.53 / 1.67 | 2.79 / 3.39 |
| SF | 1.59 / 1.59 | 2.34 / 2.09 | 3.17 / 2.53 |
| Miami | 1.63 / 1.63 | 2.01 / 2.41 | 3.05 / 3.76 |
| LA | 6.35 / 6.35 | 4.42 / 4.20 | 9.24 / 8.58 |
| Las Vegas | 4.35 / 4.35 | 4.73 / 4.55 | 6.65 / 6.01 |

No evening HRRR, P13, other neural zoo, market scores or new live forecasts were produced. This is exposed exploratory screening with only five test dates per city; not evidence of a tradable advantage.

### Execution roadmap (queued research)

1. C022 hourly city-hour matrix: catalog all 24 target hours, 15/30/60/120-minute lead buckets (include only point-in-time eligible features/marks), check midnight CT/local-date handling and publication timing. Verify historical coverage, freeze comparable cohorts; report missing combinations rather than extrapolate. First priorities SF/LA daytime, NYC/SF/Miami evening; these are data-driven exploratory leads, not selected trading policies.
2. Run applicable existing model zoo (P13 and constituent trees, MLP, recurrent models, ARIMA/ETS and ridge where implemented), persistence/trend, HRRR/NBM vintages and market-correction pools. Record physical MAE, CRPS, Brier/log loss vs matched market, coverage and explicitly non-executable fee sensitivity. Train/calibrate on prior dates, evaluate untouched history if available. Retain all results including failures. No compulsory prospective waiting period before exploration; no fake fills, no real-money actions.
3. Daily high/low: inventory Honolulu archives, current Robinhood Phoenix/LA/Seattle/Chicago and other already-trained locations; Singapore cross-venue candidate. Use target-specific models, exact settlement definitions and matched data. Keep Honolulu historical-only until listing verified.
4. Non-weather queue remains ERCOT peak demand, TSA screenings, gasoline, initial/continuing jobless claims, then CPI/PCE and macro. Verify series/settlement/vintages and market-price history before training.
5. Durable deliverables: registry of venue/series/city/target/rule version, per-hour/lead model scores, matched market benchmarks and ranked evidence-backed research leads; reject unpromising candidates quickly. User approval for expanding execution beyond current scope; roadmap itself is planning authorization only.


### All-hour physical screening checkpoint

[All-hour exploratory report](hourly-screen.md) and [720-row metrics](../../results/C022/hourly-screen/physical-metrics.csv) archived. SF leads all-hour mean MAE (1.092361 F), with 19/24 hourly post-hoc minima below 1 F. Prioritize SF research; retain other cities as controls. Four exposed test dates only; no all-hour market comparison or proof of edge yet. Next: expand market/settlement coverage and applicable model zoo, with chronological holdout and matched price benchmarks.

## 2026-12-01 — bounded weather availability closeout

[Assessment](market-coverage-assessment.md): 917 observed prefixes, 24 daily high/low cities, 6 hourly products, no verified precipitation cohort. Daily high 79,126 pair rows and daily low 18,020; hourly 10,916. Candidate new-city research or ERCOT peak-load discovery requires user authorization; no new campaign launched. Existing temperature results preserved, no further tuning.
