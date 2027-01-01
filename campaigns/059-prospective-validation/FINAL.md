# C059 final — prospective validation

**Closed early, inconclusive.** The user requested closure after the fixed coverage gate became unattainable. The original window was 2026-12-23 18:00 UTC to 2027-01-20 18:00 UTC. The remaining slots were stopped, not counted as observed misses.

## Results

- Planned slots 112
- Matched forecasts and outcomes 19 (17.0% of planned slots)
- Recorded misses 18
- Remaining unobserved slots at closure 75
- Maximum possible coverage before early closure 94/112 (83.9%), below the required 90% (101 slots)
- Ridge mean QLIKE 0.164566
- Trailing six-hour variance mean QLIKE 0.253113
- Ridge minus trailing mean QLIKE -0.088547
- Ridge won 12 of 19 paired comparisons

Lower QLIKE is better. These are descriptive results on the available matched slots. The coverage gate failed, so no conclusive performance claim is warranted. The prescribed circular seven-day block bootstrap produced 9,101 valid draws out of 10,000, below the 9,500 minimum. No interval is reported.

## Operational record

GitHub scheduling and runner delays caused missed issuance windows. Some successful jobs ran outside the allowed window and generated no forecast. A supplementary push trigger improved issuance but did not restore lost slots. No missed forecast was backfilled. The ledger preserves the original forecasts, outcomes and recorded failures.

The model and feature cutoff remained frozen. No tuning, trading, Kairon integration or new data acquisition follows from this result. Locked-Nix parity remains unverified.

[Final machine-readable report](../../results/C059/prospective/final.json) · [Ledger](../../results/C059/prospective/ledger.json) · [Frozen contract](M00-lock.md)

The financial research program C046–C059 is closed. Scheduled issuance has been removed.
