#!/usr/bin/env python3
"""Diagnose unverified 16 CT settlement rows; never infer missing payouts."""
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict

def read(p):
    with open(p,newline="") as f:
        return list(csv.DictReader(f))
root=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
pairs=read("results/C022/hourly-market-screen-v2/source-pairs.csv")
roster={r["event_contract"] for r in pairs if r["event_contract"].split("_")[1].endswith("16")}
assert len(roster)==88, len(roster)
found=defaultdict(list)
for path in sorted(root.glob("prices-*.csv")):
    for r in read(path):
        if r["event_contract"] in roster:
            found[r["event_contract"]].append({**r,"archive_file":path.name})
raw=[r for k in sorted(found) for r in found[k]]
if raw:
    with (out/"raw-price-rows.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]),lineterminator="\n")
        w.writeheader();w.writerows(raw)
summary=[]
for k in sorted(roster):
    rows=found[k]
    final=[r for r in rows if r["settlement_price"] in ("0.00","1.00")]
    summary.append(dict(contract=k,rows=len(rows),final_yes=sum(r["subtype"]=="YES" for r in final),
        final_no=sum(r["subtype"]=="NO" for r in final),
        settlement_values="|".join(sorted({r["settlement_price"] or "(blank)" for r in rows})),
        archive_files="|".join(sorted({r["archive_file"] for r in rows}))))
with (out/"diagnostic.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
    w.writeheader();w.writerows(summary)
counts=Counter("absent" if not r["rows"] else "both_final_sides" if r["final_yes"] and r["final_no"] else "no_complete_final_pair" for r in summary)
print(f"roster={len(roster)} raw_rows={len(raw)} classifications={dict(counts)}")
print("No missing settlements inferred.")
