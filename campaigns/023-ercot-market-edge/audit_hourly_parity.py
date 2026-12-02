#!/usr/bin/env python3
"""Offline comparison of every overlapping hourly actual-load value."""
import csv,sys
from pathlib import Path
from decimal import Decimal
from collections import Counter
root=Path("results/C023");out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
cols=["north_mw","south_mw","west_mw","houston_mw","total_mw"]
a=read(root/"actual-report-audit/hourly.csv");h=read(root/"physical-daily-corpus/hourly.csv")
def key(r):return (r["operating_date"],int(r["row_ordinal"]))
index={key(r):r for r in h};assert len(index)==len(h)
assert len(a)==769 and len({key(r) for r in a})==769
counts=Counter();maxdiff={c:Decimal(0) for c in cols};diffs=[]
for r in a:
    k=key(r);s=index[k]
    # Match ordered occurrence, not ambiguous wall-clock time alone.
    csv_label=r["hour_ending_raw"].replace(":","")
    html_label=s["hour_ending_raw"].replace(":","").replace(" ","").rstrip("*")
    assert csv_label==html_label,(k,csv_label,html_label)
    assert (r["dst_flag"]=="Y")==("*" in s["hour_ending_raw"]),k
    for c in cols:
        delta=Decimal(r[c])-Decimal(s[c])
        counts[c]+=int(delta==0);maxdiff[c]=max(maxdiff[c],abs(delta))
        if delta:diffs.append([*k,c,r[c],s[c],delta])
write("summary.csv",["field","pairs","exact_matches","max_abs_difference_mw"],[[c,len(a),counts[c],maxdiff[c]] for c in cols])
write("differences.csv",["operating_date","row_ordinal","field","csv_mw","html_mw","difference_mw"],diffs)
print("Hourly parity:",len(a),"aligned rows,",len(a)*len(cols),"numeric comparisons,",len(diffs),"differences. First-release identity remains unverified.")
