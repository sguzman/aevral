#!/usr/bin/env python3
"""Offline matched-date descriptive comparison. No fitting or timestamp claims."""
import csv,math,statistics,sys
from pathlib import Path
from collections import defaultdict
root=Path("results/C023")
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
base={}
for r in read(root/"physical-baselines/predictions.csv"):
    k=(r["model"],r["date"]);assert k not in base
    base[k]=(float(r["actual_mw"]),float(r["predicted_mw"]))
models=sorted({k[0] for k in base});assert len(models)==6
groups=defaultdict(list);matched=[]
for r in read(root/"operator-sample-audit/errors.csv"):
    if r["model"]!="selected":continue
    cycle=r["clock_slot"];lead=int(r["lead_days"])
    if (cycle,lead) not in (("0830",0),("1830",1)):continue
    d=r["target_date"];y=float(r["display_peak_mw"]);p=float(r["predicted_mw"])
    for m in models:
        assert (m,d) in base
        y0,p0=base[m,d];assert abs(y-y0)<.001
        e0=abs(p0-y);e1=abs(p-y)
        row=[cycle,lead,d,m,y,p0,p,e0,e1,e0-e1]
        groups[cycle,lead,m].append(row);matched.append(row)
summary=[]
for (cycle,lead,m),rr in sorted(groups.items()):
    assert len({r[2] for r in rr})==len(rr)==(7 if lead==0 else 6)
    b=statistics.mean(r[7] for r in rr);op=statistics.mean(r[8] for r in rr)
    summary.append([cycle,lead,m,len(rr),b,op,100*(b-op)/b,sum(r[9]>0 for r in rr)])
assert len(matched)==78
write("matched.csv",["clock_slot","lead_days","target_date","baseline","actual_mw","baseline_mw","operator_mw","baseline_abs_error","operator_abs_error","operator_improvement_mw"],matched)
write("summary.csv",["clock_slot","lead_days","baseline","n","baseline_mae_mw","operator_mae_mw","operator_relative_mae_reduction_pct","operator_wins"],summary)
print("78 matched comparisons across six frozen baselines and two separate cohorts; descriptive only.")
