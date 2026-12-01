#!/usr/bin/env python3
"""Inventory new-date sources only; never score or select policies."""
import csv, datetime as dt, hashlib, re, sys
from collections import defaultdict
from pathlib import Path

CITIES={"LAS":"las_vegas","LAX":"los_angeles","MIA":"miami","LGA":"new_york_city","SFO":"san_francisco"}
DATES={dt.date(2026,11,29),dt.date(2026,11,30)}
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def main():
    src,out=map(Path,sys.argv[1:])
    roster={};pairs=defaultdict(list);seen={}
    for f in sorted((src/"pairs").glob("*.csv")):
        for r in read(f):
            k=r["event_contract"];m=re.fullmatch(r"(UH|UL)(LAS|LAX|MIA|LGA|SFO)_(\d{6})_(-?\d+)",k)
            if not m:continue
            d=dt.datetime.strptime(m[3],"%m%d%y").date()
            if d not in DATES:continue
            city=CITIES[m[2]]
            z=dt.timezone(dt.timedelta(hours=-5 if m[2] in ("MIA","LGA") else -8))
            expiry=dt.datetime.combine(d+dt.timedelta(days=1),dt.time(0,45),z)
            if k not in roster:roster[k]=(d,city,m[1],int(m[4]),expiry)
            pid=r["pair_id"]
            if pid in seen:
                if seen[pid]!=r:raise ValueError("conflicting pair id")
                continue
            seen[pid]=r
            if dt.datetime.fromisoformat(r["expiration_date"])==expiry:pairs[k].append(r)
    sides=defaultdict(dict);bad=set()
    for f in sorted((src/"prices").glob("*.csv")):
        archive=dt.datetime.strptime(f.stem,"%Y%m%d").date()
        for r in read(f):
            k=r["event_contract"]
            if k not in roster:continue
            d,city,kind,strike,expiry=roster[k]
            if r["date"]!=archive.isoformat() or not d<=archive<=d+dt.timedelta(days=2):continue
            if dt.datetime.fromisoformat(r["expiration_date"])!=expiry:bad.add(k);continue
            if r["settlement_price"] not in ("0.00","1.00"):continue
            s=r["subtype"];v=int(float(r["settlement_price"]))
            if s not in ("YES","NO") or (s in sides[k] and sides[k][s]!=v):bad.add(k);continue
            sides[k][s]=v
    rows=[]
    for d in sorted(DATES):
        for city in CITIES.values():
            z=dt.timezone(dt.timedelta(hours=-5 if city in ("miami","new_york_city") else -8))
            for kind in ("UH","UL"):
                keys=[k for k,v in roster.items() if v[:3]==(d,city,kind)]
                binary=[k for k in keys if k not in bad and set(sides[k])=={"YES","NO"} and sum(sides[k].values())==1]
                row=dict(date=d.isoformat(),city=city,kind=kind,contracts=len(keys),binary_candidates=len(binary),conflicts=sum(k in bad for k in keys),daily_file=int((src/"daily"/f"{city}-{d:%Y%m%d}.csv").exists()),hourly_file=int((src/"hourly"/f"{city}-{d:%Y%m%d}.csv").exists()))
                for h in (0,6,12):
                    cut=dt.datetime.combine(d,dt.time(h),z).timestamp()
                    row[f"marks{h:02d}"]=sum(any(cut-1800<=dt.datetime.fromisoformat(r["pair_time"]).timestamp()<=cut and 0<=float(r["yes_price"])<=1 and 0<=float(r["no_price"])<=1 and abs(float(r["yes_price"])+float(r["no_price"])-1)<1e-9 and int(r["quantity"])>0 for r in pairs[k]) for k in binary)
                rows.append(row)
    write(out/"coverage.csv",list(rows[0]),rows)
    print("Inventory only:",len(roster),"contracts;",sum(r["binary_candidates"] for r in rows),"complementary binary candidates;",sum(r["marks00"]+r["marks06"]+r["marks12"] for r in rows),"candidate early marks. Official label/feature parity pending.")
if __name__=="__main__":main()
