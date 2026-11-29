# Common Lisp migration — CPU only

Approved 2026-11-29. This is the sole active development objective. All forecasting research, acquisition, market evaluation and prospective issuance are paused until migration acceptance. No GPU/CUDA/OpenCL/ROCm work or dependencies. The previous references to GPU as a future research direction are superseded, not authorized work.

Reference standard: [Common Lisp software philosophy](https://github.com/sguzman/common-lisp-software-philosophy). Existing data, results, model binaries, hashes, licenses, campaign rules and failed experiments are immutable historical evidence. Rust remains a temporary reference oracle, not the intended primary implementation. External CPU libraries and data utilities may remain where they provide specialized capabilities (e.g. ecCodes, libsvm, boosting); document exceptions. No language-purity-driven deletion of historical scripts.

## Acceptance gates

| ID | Deliverable | Status |
|---|---|---|
| M00 | Pause, inventory, frozen reference and roadmap | Implemented; review inventory completeness |
| M01 | SBCL/ASDF/FiveAM and pinned Nix, clean CI | Verified initial clean CI (46290602480) |
| M02 | Numerical primitives, deterministic RNG, dense/MLP, Adam/SGD, artifacts | Verified (154 synthetic + 48 actual trained values exact; byte-identical artifacts) |
| M03 | RNN/GRU/LSTM, CNN/TCN, attention, all neural variants | All core architectures and C010 strategies verified (19046 M03 exact values); C012 model-local trainer and C009/legacy registry implemented, both parity pending |
| M04 | Statistical model zoo, feature engineering, P13 and CPU native-library adapters | Independent foundation started: Cholesky, streamed QR, OLS/ridge, calendar and AR/ARX/VAR/VARX implemented; verification pending; M03 still open |
| M05 | Data/metadata, validation, acquisition, provenance, point-in-time safety | Pending |
| M06 | Campaign orchestration, scoring, market paper replay and report parity | Pending |
| M07 | Deployment CLI, artifact compatibility, native executable and performance | Pending |
| M08 | Complete coverage audit, clean reproducibility, switch default, handoff | Pending |

Each gate requires a tracked implementation inventory, positive and negative tests, clean-process CI, and explicit reference comparisons. Partial completion is never a passed gate. See [inventory](INVENTORY.md) and [status](STATE.md).

## Numerical contract

For new cross-language fixtures, inputs, row identities, seeds, shapes, timestamps, hashes, split membership, threshold labels and eligibility decisions must match exactly. Require exact integer and byte-format parity where defined. For float64 prediction and gradient fixtures, predeclare abs <= 1e-10 + 1e-10*abs(reference), with finite values; for long iterative fitting compare step checkpoints and frozen cohort metrics, disclose drift and investigate before accepting. Do not widen tolerances after seeing failures without documenting rationale and independently testing. Reproduce existing serialized inference states before claiming artifact compatibility. Preserve Rust semantics of RNG (64-bit wrapping), floating operation order, activation functions, rounding and optimizer parameter traversal. For aggregate financial/market scores preserve cutoff and strict payout checks; no new data or positions.

## Performance and workflow

SBCL native CPU code, specialized double-float arrays, measured type declarations, ASDF systems, FiveAM, Nix lock unchanged, GitHub Actions. Prefer interactive compilation and a reusable model protocol over one-off binaries. Benchmark representative CPU training/inference, cold/warm builds, RSS and throughput with equal workloads before retiring references. Define acceptable performance budgets from measured baselines; don't claim parity from synthetic smoke tests. Use no GPU backend.

Completion: all active capabilities covered or explicit user-approved exceptions, tests/benchmarks and artifact compatibility verified, Lisp primary, existing historical evidence preserved, C022 resumable at its exact paused checkpoint. No forecasting campaign may resume until migration is accepted.
