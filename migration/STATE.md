# Migration continuation state

Active: M00/M01. CPU-only Common Lisp migration approved; all research paused. Reference: 474352f76abd18b502ae21eae6dbc72aca3cfdb3.

C022 pause checkpoint: [temperature zoo lock](../campaigns/022-weather-market-edge/temperature-zoo-lock.md), [verified audit](../results/C022/frozen-daily-audit/), [Nov28 replay](../results/C022/nov28-daily-replay/). Last known verified live coverage zero, settlement archive 404; synthetic replay passed 73 contracts/36 early marks. Latest retry had failed status; do not treat it as new evidence or launch another research run during migration. Six frozen policies remain unchanged, no actual money. Do not initiate Nov29 prospective issue or backfill missed dates.

Progress: roadmap and first-pass inventory committed with Lisp scaffold; M01 requires clean CI execution, no model port complete yet. Next verify M01, then port dense model inference/training and Adam with deterministic Rust fixture parity. Retain Rust reference and unchanged historical results. No GPU work.

Foundation commit [ab184fc](https://github.com/sguzman/aevral/commit/ab184fcd104e11b91f195f8c25b101905c22d762) verified on main; [Lisp CI 46290602480](https://github.com/sguzman/aevral/actions/runs/46290602480) in progress at check, Nix installer passed and clean SBCL/FiveAM check running. Existing Nix lock retained, legacy default shell preserved. No new forecasting research or acquisition launched. M01 remains unverified until CI succeeds.
