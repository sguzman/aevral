# P08 expanded center selection — frozen 2026-12-04
P07.md (88009cf) selection rule: lowest 2024 city-equal mean per-site MAE ratio to E08 among the six fixed fifth-member means, strictly below 1, tie original P02 order. All 16 development folds verified; no assessment scores used. Workflow 47448333151 success, Rust checks 47448333108 success. Source results/C024/p07/development/overall.csv blob b0c0578f7e12837ba02655cb0a8cb76730c98c72, 288 rows; each candidate has eight 2024 sites.
recipe,ratio,wins_of_8
E08+TM-B,0.9957007645778749,6
E08+MC-C,0.9957673241135,7
E08+PT-C,0.999400271622375,5
E08+SD-C,1.001216664717125,5
E08+MB-C,1.001709145712125,5
E08+MM-C,1.001911744895375,3

Selected E08+TM-B (TSMixer) by exact frozen primary metric, not pooled absolute MAE or win count. Relative improvement 0.42992354221251%; near tie with ModernTCN (0.42326758865%); difference ~0.00666 percentage points, no significance claim. In 2023 MC-C has lower ratio (0.9951929959346251) than TM-B (0.995664300134125); 2023 not used for selection. Preserve all six in P07. P08 shifted P13 marginal adaptation uses E08+TM-B minus E08 point as fixed additive shift, per P07.md, common dependence ranks across centers. No refits, no outcome-based changes. Exact P08 dependence/score recipe remains to be locked before trajectory execution. Next implement/test learned stacks and P13 calibration. Budget unchanged 238/650.
