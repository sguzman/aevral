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
    obs=defaultdict(dict)
    for r in read(out/"observations.csv"):
        key=(r["city"],r["local_date"]);t=int(r["valid_utc_s"])
        assert t not in obs[key]
        obs[key][t]=int(r["kelvin_cent"])
    labels={}
    for p in sorted((src/"daily").glob("*.csv")):
        city,day=p.stem.rsplit("-",1);d=dt.datetime.strptime(day,"%Y%m%d").date()
        east=city in ("miami","new_york_city");zone="EST" if east else "PST"
        z=dt.timezone(dt.timedelta(hours=-5 if east else -8))
        start=int(dt.datetime.combine(d,dt.time(),z).timestamp());a=obs[city,day]
        complete=set(a)==set(range(start,start+86400,3600))
        with p.open(newline="") as f:rows=list(csv.reader(f))
        assert len(rows)==6 and rows[0][0]=="City" and rows[1][0]=="Updated at"
        assert rows[3]==["Variable","Resolution Value (F)","Recorded At","Raw Value (Kelvin)"]
        for v,y,clock,k in rows[4:]:
            kind={"Daily high temperature":"UH","Daily low temperature":"UL"}[v]
            k=Decimal(k);cent=int(k*100);assert k*100==cent
            y=int(y);assert int(((k-Decimal("273.15"))*Decimal("1.8")+32).quantize(Decimal("1"),rounding=ROUND_HALF_UP))==y
            assert clock.endswith(" "+zone)
            h=dt.datetime.strptime(clock.removesuffix(" "+zone),"%I:%M %p").time()
            assert h.minute==0
            t=int(dt.datetime.combine(d,h,z).timestamp())
            parity=complete and (max(a.values()) if kind=="UH" else min(a.values()))==cent and a.get(t)==cent
            labels[city,day,kind]=dict(city=city,local_date=day,kind=kind,resolution_f=y,kelvin_cent=cent,recorded_utc_s=t,hours=len(a),complete=int(complete),parity=int(parity))
    assert len(labels)==20 and all(r["parity"] for r in labels.values())
    write(out/"daily-labels.csv",list(next(iter(labels.values()))),labels.values())
    pairs=defaultdict(list);roster={};seen={}
    for f in sorted((src/"pairs").glob("*.csv")):
        for r in read(f):
            k=r["event_contract"];m=re.fullmatch(r"(UH|UL)(LAS|LAX|MIA|LGA|SFO)_(112926)_(-?\d+)",k)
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
        y=labels[city,d.strftime("%Y%m%d"),kind]["resolution_f"]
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
    assert len(roster)==80 and sum(r["binary_verified"] for r in diag)==80 and len(marks)==33
    write(out/"payout-parity.csv",list(diag[0]),diag)
    write(out/"verified-marks.csv",list(marks[0]),marks)
    print("20 exact daily labels; 80 Nov29 strict binary payouts; 33 early marks; Nov30 settlement gate deferred")
if __name__=="__main__":main()
