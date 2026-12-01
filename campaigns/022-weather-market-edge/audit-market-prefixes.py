#!/usr/bin/env python3
"""Unfiltered product prefix inventory; no contract semantics inferred."""
import csv,sys
from pathlib import Path
from collections import defaultdict
src,out=map(Path,sys.argv[1:])
a=defaultdict(lambda:{"contracts":set(),"pair_dates":set(),"price_dates":set(),"pair_rows":0,"price_rows":0,"example":""})
for kind in ("pairs","prices"):
    for p in sorted((src/kind).glob("*.csv")):
        with p.open(newline="") as f:
            for r in csv.DictReader(f):
                k=r["event_contract"];prefix=k.split("_",1)[0];v=a[prefix]
                v["contracts"].add(k);v["example"]=v["example"] or k
                v["pair_dates" if kind=="pairs" else "price_dates"].add(p.stem)
                v["pair_rows" if kind=="pairs" else "price_rows"]+=1
with (out/"prefixes.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(["prefix","contracts","pair_days","price_days","pair_rows","price_rows","example"])
    for k,v in sorted(a.items()):
        w.writerow([k,len(v["contracts"]),len(v["pair_dates"]),len(v["price_dates"]),v["pair_rows"],v["price_rows"],v["example"]])
assert a,"empty unfiltered inventory"
print("Distinct unfiltered prefixes:",len(a))
