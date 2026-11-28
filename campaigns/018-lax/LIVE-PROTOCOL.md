# C018 live extension conflict handling

The independently audited 2000–2025 LAX snapshot and 2025 assessment are frozen. The first live attempt (run 46153982228, artifact 15267071301) failed during ingestion of the new 2026 observations, with a conflicting temperature report at UTC minute 13873220 (since 2000-01-01). This is not a missing-data forecast outcome; no forecast or fitted model was produced.

For the live extension only, quarantine the exact union of conflicting temperature or covariate timestamps on or after 2026-01-01 00:00 UTC. Mark the entire conflicting report unavailable in both archives; retain the existing latest-report completed-hour policy and do not impute or select between conflicting values. Conflicts before that boundary still fail. Log every quarantined UTC timestamp and its count for training and inference. Apply the unchanged causal-history and complete-label gates. Historical assessment uses strict ingestion unchanged; KSEA retains its existing legacy policy. No numerical recipe, training budget, or assessment result is changed.

Retry the live workflow with freshly frozen observation snapshots and retain acquisition, model, and forecast hashes. A missing exact causal origin may be reported as unavailable, but other errors must fail the workflow.
