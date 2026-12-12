# C046 — final source and causal dataset report

Closed 2026-12-12. All final gap-aware acceptance gates passed. The original strict complete-panel gate failed and is preserved, not relabeled as success.

| Gate | Evidence | Disposition |
|---|---|---|
| M00 | Run49006643472;12/12 archives,58032 rows | PASS |
| M01 | Run49008638486;166 pinned archives,140 complete,26 incomplete | FAIL complete-panel criterion |
| M01R | Run49011855869;26 pinned restorations,1454976 expected,1454036 usable,924 absent,16 quarantined invalid close timestamps | PASS gap-aware criterion |
| M02 | Run49014261863;6/6 sampled official hourly archives,4464 exact canonical records | PASS |
| M03 | Run49015232225;166 restores,74748217 ZIP bytes,455392 eligible rows,24 support groups,18 features,4 labels | PASS |
| Rust | Run49015232245 | PASS |

Independent numerical audit:9107840 value comparisons; max return discrepancy0, RV3.4833247397614286e-14, quote0.04296112060546875 USDT, trade counts0. All prelocked tolerances passed. Exact key digest2030c8bb2c293027270b94dd2011fb97984edc58fc72dd632a17fd99eb378bf2; panel digest1faca02bee9ba8b1f9b005d6cca59ef77ecc0fdb90aedab2ec7eba46a737fc88 (execution fingerprint, not cross-platform guarantee). See [evidence](../../results/C046/m03/), [support](../../results/C046/m01r/support.csv), [source attribution](../../results/C046/README.md).

Fixed BTCUSDT and ETHUSDT sentinel assets, not a representative universe; 5-minute Jan2020–Nov2026 archives; hourly origins; horizons1/6/24/168h; log return, realized variance, USDT quote volume, trade counts. Per asset train32289/32214/31944/29880, dev8783/8778/8760/8616, assessment16608 each horizon; same joint support. Gaps retained without interpolation. Historical closed-bar availability is not proof of live delivery latency. No forecasts fitted or scores computed. Assessment labels computed only for numerical verification, not model selection or performance measurement.

Binance source terms restrict this lane to noncommercial research; no commercial or Kairon operational reuse, no raw redistribution. Evidence fingerprints and scripts persist, raw bars and row-level panel regenerated ephemerally. No alternate source or rights lane approved by this closure. C047 may proceed with bounded train/development-only classical baseline screening, no assessment scoring.
