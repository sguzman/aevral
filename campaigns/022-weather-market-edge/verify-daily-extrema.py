#!/usr/bin/env python3
"""Verify direct daily labels and strict payout parity on locked five-city cohort."""
import csv,datetime as dt,sys,re
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
from collections import defaultdict
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,a,fields=None):
    if fields is None:fields=list(a[0])
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(a)
def main():
    src,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
    obs=defaultdict(dict)
    for r in read(Path("results/C022/nov28-check/observations.csv")):
        obs[r["city"],r["local_date"]][int(r["valid_utc_s"])]=int(r["kelvin_cent"])
    daily={}
    for p in sorted((src/"daily").glob("*.csv")):
        city,day=p.stem.rsplit("-",1)
        zone="EST" if city in ("miami","new_york_city") else "PST"
        offset=-5 if zone=="EST" else -8
        z=dt.timezone(dt.timedelta(hours=offset))
        d=dt.datetime.strptime(day,"%Y%m%d").date()
        with p.open(newline="") as f:rows=list(csv.reader(f))
        assert len(rows)==6 and rows[0][0]=="City" and rows[1][0]=="Updated at"
        assert rows[3]==["Variable","Resolution Value (F)","Recorded At","Raw Value (Kelvin)"]
        a=obs[city,day];start=int(dt.datetime.combine(d,dt.time(),z).timestamp())
        complete=set(a)==set(range(start,start+86400,3600))
        for v,y,clock,k in rows[4:]:
            typ={"Daily high temperature":"UH","Daily low temperature":"UL"}[v]
            y=int(y);k=Decimal(k);cent=int(k*100);assert k*100==cent
            assert int(((k-Decimal("273.15"))*Decimal("1.8")+32).quantize(Decimal("1"),rounding=ROUND_HALF_UP))==y
            assert clock.endswith(" "+zone)
            h=dt.datetime.strptime(clock.removesuffix(" "+zone),"%I:%M %p").time()
            assert h.minute==0
            t=int(dt.datetime.combine(d,h,z).timestamp())
            parity=complete and (max(a.values()) if typ=="UH" else min(a.values()))==cent and a.get(t)==cent
            daily[city,day,typ]=dict(city=city,local_date=day,kind=typ,resolution_f=y,kelvin_cent=cent,recorded_utc_s=t,hours=len(a),complete=int(complete),parity=int(parity))
    assert len(daily)==130
    write(out/"daily-labels.csv",list(daily.values()))
    cohort=[r for r in daily.values() if "20261123"<=r["local_date"]<="20261128"]
    assert len(cohort)==60 and all(r["parity"] for r in cohort)
    eligible={};diag=[]
    for r in read(src/"roster.csv"):
        if not r["city"]:continue
        d=dt.date.fromisoformat(r["contract_date"]);day=d.strftime("%Y%m%d")
        city=r["city"];typ=r["kind"];y=daily[city,day,typ]["resolution_f"]
        offset=-5 if city in ("miami","new_york_city") else -8
        expiry=dt.datetime.combine(d+dt.timedelta(days=1),dt.time(0,45),dt.timezone(dt.timedelta(hours=offset)))
        assert dt.datetime.fromisoformat(r["expiry"])==expiry
        strike=int(r["strike"]);outcome=int(y>strike if typ=="UH" else y<strike)
        binary=r["binary"]=="1"
        if binary:
            assert int(r["yes_payout"])==outcome and int(r["no_payout"])==1-outcome
            eligible[r["contract"]]=outcome
        diag.append(dict(contract=r["contract"],city=city,kind=typ,local_date=day,strike=strike,daily_resolution=y,strict_outcome=outcome,binary_verified=int(binary),equality=int(strike==y)))
    assert len(eligible)==337
    write(out/"payout-parity.csv",diag)
    marks=[]
    for r in read(src/"candidate-marks.csv"):
        if r["contract"] not in eligible:continue
        assert int(r["yes_payout"])==eligible[r["contract"]]
        marks.append(dict(**r,strict_verified=1))
    assert len(marks)==243
    write(out/"verified-marks.csv",marks)
    print("Daily labels:",len(daily),"exact complete assessment extrema:",len(cohort),"strict payout parity:",len(eligible),"matched marks:",len(marks))
if __name__=="__main__":main()
