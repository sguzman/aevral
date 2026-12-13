# C053 final — tail risk and path-event probabilities

Closed 2026-12-13. M01A run49063235519 passed 5,184,640 numerical comparisons; evidence c254aa99564ea3e808cf578f68c6a413007d32a0. M01B run49065348896 passed independent reconstruction of 1,397,480 probabilities, 2,021,232 sorted residuals,838,488 exact empirical counts and1536 synthetic boundaries; evidence b5dc81d9d182c43285f503e54ca82aebaa3e28ab. M02 run49120364842 passed both frozen statistical gates and persisted aggregate evidence b760ee86e9ef3af1d9d3bfee6e8f8ad74d3359be (../../results/C053/m02/). All 30,000 shared draws jointly valid. Max replay Brier discrepancy7.799316747991725e-15, adjusted upper9.71445146547012e-17, critical value1.9095836023552692e-14; exact event, tie, calendar concentration and classification checks passed.

| Event | Robust | Suggestive | No observed improvement |
|---|---:|---:|---:|
| Lower terminal return |6|10|16|
| Upper terminal return |6|14|12|
| Drawdown |5|12|15|
| Large five-minute movement |1|8|23|
| Total |18|44|66|

By horizon 1h:15/11/6;6h:3/16/13;24h:0/12/20;168h:0/5/27. BTC9 robust/23 suggestive/32 none; ETH9/21/34. Calendar2 robust, empirical persistence0, empirical multiscale7, ridge event9. All robust tasks nondegenerate. Relative Brier reduction descriptive; statistical gate uses paired absolute Brier difference and simultaneous intervals.

## M03 development-only reference selections

Select lowest observed Brier among robust nondegenerate candidates, retain empirical_static on all remaining tasks (23 of32). No further tuning.

| Asset | H | Event | Candidate | Brier reduction | Primary adjusted 336h interval |
|---|---:|---|---|---:|---|
| BTC |1|lower_return|ridge_event|3.585%|[-.001793034565,-.000649312995]|
| BTC |1|upper_return|empirical_multiscale|3.883%|[-.002049598619,-.000540133220]|
| BTC |1|drawdown|empirical_multiscale|7.284%|[-.003586669499,-.000345103448]|
| BTC |6|lower_return|ridge_event|2.208%|[-.001184493488,-.000161847893]|
| ETH |1|lower_return|ridge_event|3.730%|[-.001562921967,-.000557675901]|
| ETH |1|upper_return|empirical_multiscale|5.118%|[-.002173066470,-.000589816556]|
| ETH |1|drawdown|empirical_multiscale|9.238%|[-.003830560793,-.000171440193]|
| ETH |1|large_move|ridge_event|8.525%|[-.002699233398,-.000068009040]|
| ETH |6|upper_return|empirical_multiscale|5.883%|[-.002020590648,-.000288162495]|

All selected upper bounds negative at all three block lengths. Multiscale improves over persistence descriptively on all 16 short-horizon task groups, but no separate inferential claim. No robust persistence candidate against static. Longer horizons often worsen static; do not expand search to rescue weak results. 

## Rare-event concentration and limitations

One-hour drawdown events BTC239 and ETH187; occupy51/53 and44/53 nonoverlapping168h origin blocks. Seven-day drawdown events BTC109 and ETH134 each occupy only1 of52 origin blocks; overlapping labels not independent observations. BTC168h large_move zero observed events (degenerate), no promotion even if a challenger had lower loss. All tasks retained. Training-defined tail thresholds not necessarily 5% event frequency in development. Drawdown based on five-minute closes, not intrabar extremes; large_move proxy not statistically identified jumps. No independent confirmation from repeatedly reused 2024 development; no assessment scoring, prospective, economic or trading claims, commercial/Kairon reuse, raw publication or locked-Nix parity verification. C053 closed; C054 futures/basis/funding feasibility active next under existing program, conditional on source coverage, provenance and terms; no acquisition before gate lock.
