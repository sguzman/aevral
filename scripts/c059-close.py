"""Close the frozen C059 program after the prospective window."""
import json,pathlib
root=pathlib.Path("results/C059/prospective")
r=json.loads((root/"final.json").read_text())
p=pathlib.Path("campaigns/059-prospective-validation/FINAL.md")
if not p.exists():
 p.write_text(f"""# C059 final — prospective validation

The fixed 112-slot window has ended. Matched outcomes: {r['matched']}/112 ({r['coverage']:.1%}). Coverage gate: {'passed' if r['conclusive'] else 'inconclusive'}.

Ridge mean QLIKE: {r['ridge_mean_qlike']}. Trailing mean QLIKE: {r['trailing_mean_qlike']}. Ridge minus trailing: {r['mean_delta']}. Circular seven-day block bootstrap 95% interval: {r['block_bootstrap_95']}.

These results cover ETH six-hour realized variance with the frozen lead-time-aligned model. Missing or late forecasts and unavailable outcomes are excluded without imputation. No model selection or trading action follows. The ledger and model are in [prospective evidence](../../results/C059/prospective/). Locked-Nix parity remains unverified.

The financial research program C046–C059 is closed. No further acquisition or testing is scheduled.
""")
 q=pathlib.Path("campaigns/FINANCE-PROGRAM.md");s=q.read_text()
 old="C059 prospective validation is active: [frozen contract](059-prospective-validation/M00-lock.md), [initialization evidence](../results/C059/init/), 112 six-hour slots from 2026-12-23 18:00 UTC to 2027-01-20 18:00 UTC. Scheduled issue-time forecasts and maturity checks precede automatic closure."
 assert old in s
 q.write_text(s.replace(old,"C059 closed: [prospective final report](059-prospective-validation/FINAL.md). The financial research program is closed."))
 q=pathlib.Path("STATE.md");s=q.read_text()
 q.write_text("# C059 closed — prospective validation\n\n[Final report](campaigns/059-prospective-validation/FINAL.md). The fixed prospective window ended and the program is closed.\n\n"+s)
