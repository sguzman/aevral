# Rust restoration — 2026-12-01

The user explicitly approved returning to Rust and archiving the incomplete Common Lisp migration. No history rewrite is needed.

## Preserved evidence

- Pre-migration Rust checkpoint: [474352f](https://github.com/sguzman/aevral/commit/474352f76abd18b502ae21eae6dbc72aca3cfdb3).
- Complete Lisp experiment: [archive/common-lisp](https://github.com/sguzman/aevral/tree/archive/common-lisp), verified at `42450f776f5062846b3454050347ffb8e301944e` before changing main. All 54 migration commits, source, fixtures, oracle scripts, roadmap, and logs remain reachable. [Migration state](https://github.com/sguzman/aevral/tree/archive/common-lisp/migration/STATE.md) and [frozen LAX fixture](https://github.com/sguzman/aevral/tree/archive/common-lisp/migration/fixtures/lax-dense).
- Last accepted Lisp evidence: [CI 46329961276](https://github.com/sguzman/aevral/actions/runs/46329961276), 37,998 cumulative comparisons including eight smoothing recipes. These are implementation checks, not new forecasting results.
- Last Markov parity [CI 46334362202](https://github.com/sguzman/aevral/actions/runs/46334362202) failed in the extracted Rust oracle before numerical comparisons. Markov parity is not accepted; archived as unfinished. Rust checks [46334362255](https://github.com/sguzman/aevral/actions/runs/46334362255) passed.

## Restoration contract

Restore the entire pre-migration tree, including Rust source, Cargo manifest/lock, original pinned Nix shells, research artifacts, and workflows. Change only README, roadmap, continuation state and this note. Keep the archived experiment separate from the active build. No force push. The new Rust checks must be inspected before declaring restoration verified. Historical evidence is immutable. No new forecast or acquisition in the restoration commit.

## Next research checkpoint

C022 remains paper-only. The latest pre-migration change is recorded in [temperature-zoo-lock.md](campaigns/022-weather-market-edge/temperature-zoo-lock.md): [replay repair 46286230711](https://github.com/sguzman/aevral/actions/runs/46286230711) passed synthetic fixture verification (73 contracts, 44 marks, prior predictions unchanged within declared tolerances); the genuine Nov 28 settlement archive returned HTTP 404, and zero new verified contracts or marks were accepted. Next, retry only genuine settlement availability and run the existing isolated replay if available; record availability honestly. Do not backfill prospective forecasts or substitute synthetic settlement evidence. No actual orders, GPU work, new campaign, or speculative retuning. The existing research lock and manual issue/capture requirements remain binding.

## Verification status

Archive branch verified before restoration. Rust source and historical evidence must match the baseline tree exactly; verify the tree and new CI after publication. Further implementation/research iteration can use Medium after restoration acceptance.
