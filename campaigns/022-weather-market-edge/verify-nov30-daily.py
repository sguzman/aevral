#!/usr/bin/env python3
"""Verify new official extrema against hourly observations and actual payouts."""
import csv, datetime as dt, re, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
CITIES={"LAS":"las_vegas","LAX":"los_angeles","MIA":"miami","LGA":"new_york_city","SFO":"san_francisco"}

def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def main():
    src,out=map(Path,sys.argv[1:])
    labels={(r["city"],r["local_date"],r["kind"]):r for r in read(Path("results/C022/daily-extension-verified/daily-labels.csv")) if r["local_date"]=="20261130"}
    assert len(labels)==10 and all(r["complete"]=="1" and r["parity"]=="1" for r in labels.values())
    # Weather label/observation parity is already verified and hash-pinned.
    pairs=defaultdict(list);roster={};seen={}
    for f in sorted((src/"pairs").glob("*.csv")):
        for r in read(f):
            k=r["event_contract"];m=re.fullmatch(r"(UH|UL)(LAS|LAX|MIA|LGA|SFO)_(113026)_(-?\d+)",k)
            if not m:continue
            d=dt.datetime.strptime(m[3],"%m%d%y").date();city=CITIES[m[2]]
            z=dt.timezone(dt.timedelta(hours=-5 if m[2] in ("MIA","LGA") else -8))
            expiry=dt.datetime.combine(d+dt.timedelta(days=1),dt.time(0,45),z)
            assert dt.datetime.fromisoformat(r["expiration_date"])==expiry
            roster[k]=(city,d,m[1],int(m[4]),expiry,z)
            pid=r["pair_id"]
            if pid in seen:assert seen[pid]==r;continue
            seen[pid]=r;pairs[k].append(r)
    sides=defaultdict(dict)
    for f in sorted((src/"prices").glob("*.csv")):
        archive=dt.datetime.strptime(f.stem,"%Y%m%d").date()
        for r in read(f):
            k=r["event_contract"]
            if k not in roster:continue
            city,d,kind,strike,expiry,z=roster[k]
            if r["date"]!=archive.isoformat() or not d<=archive<=d+dt.timedelta(days=2):continue
            assert dt.datetime.fromisoformat(r["expiration_date"])==expiry
            if r["settlement_price"] not in ("0.00","1.00"):continue
            s=r["subtype"];v=int(float(r["settlement_price"]))
            assert s in ("YES","NO") and sides[k].get(s,v)==v
            sides[k][s]=v
    diag=[];marks=[]
    for k,(city,d,kind,strike,expiry,z) in sorted(roster.items()):
        y=int(labels[city,d.strftime("%Y%m%d"),kind]["resolution_f"])
        expected=int(y>strike if kind=="UH" else y<strike)
        s=sides[k];binary=set(s)=={"YES","NO"} and sum(s.values())==1
        if binary:assert s["YES"]==expected and s["NO"]==1-expected
        diag.append(dict(contract=k,city=city,local_date=d.isoformat(),kind=kind,strike=strike,resolution_f=y,binary_verified=int(binary),strict_outcome=expected))
        if not binary:continue
        for h in (0,6,12):
            cut=int(dt.datetime.combine(d,dt.time(h),z).timestamp())
            eligible=[]
            for r in pairs[k]:
                t=dt.datetime.fromisoformat(r["pair_time"]).timestamp()
                a,b=float(r["yes_price"]),float(r["no_price"])
                if cut-1800<=t<=cut and 0<=a<=1 and 0<=b<=1 and abs(a+b-1)<1e-9 and int(r["quantity"])>0:eligible.append((t,r["pair_id"],r))
            if eligible:
                _,_,r=max(eligible,key=lambda x:(x[0],x[1]))
                marks.append(dict(contract=k,city=city,contract_date=d.isoformat(),kind=kind,cutoff_local_hour=h,cutoff_utc_s=cut,mark_time=r["pair_time"],pair_id=r["pair_id"],yes_mark=r["yes_price"],no_mark=r["no_price"],derived_f=y,yes_payout=expected,diagnostic="strict_payout_match",strict_verified=1))
    assert len(roster)>=92, "incomplete original candidate roster"
    assert diag
    # Incomplete payouts are explicit coverage, never invented outcomes.
    write(out/"payout-parity.csv",list(diag[0]),diag)
    with Path("results/C022/daily-extension-verified/verified-marks.csv").open(newline="") as f:fields=csv.DictReader(f).fieldnames
    write(out/"verified-marks.csv",fields,marks)
    print("Nov30 roster",len(roster),"verified payouts",sum(r["binary_verified"] for r in diag),"early marks",len(marks))
if __name__=="__main__":main()
