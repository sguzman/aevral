#!/usr/bin/env python3
"""Inventory daily-extrema contracts and diagnostic payout parity, not forecasts."""
import csv,datetime as dt,hashlib,re,sys
from pathlib import Path
from collections import defaultdict
CITIES={"LAS":"las_vegas","LAX":"los_angeles","MIA":"miami","LGA":"new_york_city","SFO":"san_francisco"}
CT=dt.timezone(dt.timedelta(hours=-6))
UTC=dt.timezone.utc
def read(p):
    with open(p,newline="") as f:return list(csv.DictReader(f))
def write(p,rows,fields=None):
    if fields is None:
        assert rows,p
        fields=list(rows[0])
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def parse(k):
    m=re.fullmatch(r"(UH|UL)([A-Z0-9]+)_(\d{6})_(-?\d+)",k)
    if not m:return None
    try:d=dt.datetime.strptime(m[3],"%m%d%y").date()
    except ValueError:return None
    return m[1],m[2],d,int(m[4])
def main():
    pairs,prices,out=map(Path,sys.argv[1:4])
    out.mkdir(parents=True,exist_ok=True)
    rows=defaultdict(list);prefix=defaultdict(set);seen={};roster={}
    for f in sorted(pairs.glob("*.csv")):
        for r in read(f):
            k=r["event_contract"];code=k.split("_")[0]
            prefix[code].add(k)
            v=parse(k)
            if not v:continue
            pid=r["pair_id"]
            if pid in seen:
                assert seen[pid]==r,"conflicting pair id"
                continue
            seen[pid]=r
            typ,ticker,d,strike=v
            if not dt.date(2026,11,23)<=d<=dt.date(2026,11,28):continue
            rows[k].append(r)
            expiry=r["expiration_date"]
            if k in roster:assert roster[k]["expiry"]==expiry
            else:roster[k]=dict(contract=k,product=typ+ticker,kind=typ,ticker=ticker,contract_date=d.isoformat(),strike=strike,expiry=expiry)
    write(out/"all-prefixes.csv",[dict(product=k,contracts=len(v)) for k,v in sorted(prefix.items())])
    assert roster,"no daily extrema roster"
    pset=defaultdict(dict);raw_prices=[]
    for f in sorted(prices.glob("*.csv")):
        day=dt.datetime.strptime(f.stem.removeprefix("prices-"),"%Y%m%d").date()
        for r in read(f):
            k=r["event_contract"]
            if k not in roster:continue
            d=dt.date.fromisoformat(roster[k]["contract_date"])
            if not d<=day<=d+dt.timedelta(days=2) or r["date"]!=day.isoformat():continue
            assert r["expiration_date"]==roster[k]["expiry"]
            if r["subtype"] not in ("YES","NO"):raise ValueError("payout side")
            raw_prices.append(dict(**r,archive_date=day.isoformat()))
            if r["settlement_price"] not in ("0.00","1.00"):continue
            side=r["subtype"];val=int(float(r["settlement_price"]))
            if side in pset[k]:assert pset[k][side]==val,"conflicting binary payout"
            pset[k][side]=val
    obs=defaultdict(dict)
    for r in read("results/C022/nov28-check/observations.csv"):
        d=r["local_date"];c=r["city"];t=int(r["valid_utc_s"])
        assert t not in obs[c,d]
        obs[c,d][t]=int(r["kelvin_cent"])
    def round_f(k):
        n=9*(k-27315)+16000
        return (-1 if n<0 else 1)*((abs(n)+250)//500)
    extrema=[]
    for (c,d),a in sorted(obs.items()):
        if not "20261123"<=d<="20261128":continue
        off=5 if c in ("new_york_city","miami") else 8
        start=int(dt.datetime.strptime(d,"%Y%m%d").replace(tzinfo=UTC).timestamp())+off*3600
        complete=set(a)==set(range(start,start+86400,3600))
        extrema.append(dict(city=c,local_date=d,hours=len(a),complete=int(complete),high_kelvin_cent=max(a.values()),low_kelvin_cent=min(a.values()),high_f=round_f(max(a.values())),low_f=round_f(min(a.values()))))
    write(out/"hourly-derived-extrema.csv",extrema)
    ex={(r["city"],r["local_date"]):r for r in extrema if r["complete"]}
    summaries=[];marks=[]
    for k,r in sorted(roster.items()):
        d=dt.date.fromisoformat(r["contract_date"]);city=CITIES.get(r["ticker"])
        e=ex.get((city,d.strftime("%Y%m%d")))
        payouts=pset[k]
        y=payouts.get("YES");n=payouts.get("NO")
        binary=y is not None and n is not None and y+n==1
        val=e["high_f" if r["kind"]=="UH" else "low_f"] if e else None
        inclusive=int(val>=r["strike"] if r["kind"]=="UH" else val<=r["strike"]) if val is not None else None
        strict=int(val>r["strike"] if r["kind"]=="UH" else val<r["strike"]) if val is not None else None
        diag="not_initial_city" if city is None else "incomplete_hours" if e is None else "missing_binary_payout" if not binary else "inclusive_match" if y==inclusive else "inclusive_mismatch"
        summaries.append(dict(**r,city=city or "",pairs=len(rows[k]),yes_payout=y,no_payout=n,binary=int(binary),derived_f=val,inclusive_outcome=inclusive,strict_outcome=strict,diagnostic=diag))
        if not city:continue
        zone=dt.timezone(dt.timedelta(hours=-5 if city in ("miami","new_york_city") else -8))
        for hour in (0,6,12,18,21):
            cut=dt.datetime.combine(d,dt.time(hour),zone).timestamp()
            eligible=[]
            for p in rows[k]:
                t=dt.datetime.fromisoformat(p["pair_time"]).timestamp()
                q=float(p["yes_price"]);z=float(p["no_price"])
                if cut-1800<=t<=cut and 0<=q<=1 and 0<=z<=1 and abs(q+z-1)<1e-9 and int(p["quantity"])>0:
                    eligible.append((t,p["pair_id"],p))
            if eligible:
                t,pid,p=max(eligible,key=lambda x:(x[0],x[1]))
                marks.append(dict(contract=k,city=city,contract_date=d.isoformat(),kind=r["kind"],cutoff_local_hour=hour,cutoff_utc_s=int(cut),mark_time=p["pair_time"],pair_id=pid,yes_mark=p["yes_price"],no_mark=p["no_price"],derived_f=val,yes_payout=y,diagnostic=diag))
    write(out/"roster.csv",summaries)
    write(out/"candidate-marks.csv",marks,["contract","city","contract_date","kind","cutoff_local_hour","cutoff_utc_s","mark_time","pair_id","yes_mark","no_mark","derived_f","yes_payout","diagnostic"])
    if raw_prices:write(out/"source-payouts.csv",raw_prices)
    raw=[r for k in sorted(rows) if roster[k]["ticker"] in CITIES for r in rows[k]]
    if raw:write(out/"source-pairs-five-cities.csv",raw)
    agg=defaultdict(lambda:defaultdict(int))
    for r in summaries:
        key=(r["product"],r["contract_date"]);a=agg[key];a["contracts"]+=1;a["pairs"]+=r["pairs"];a["binary"]+=r["binary"]
        a[r["diagnostic"]]+=1
        if r["binary"] and r["derived_f"]==r["strike"]:
            a["threshold_equality"]+=1
            if r["yes_payout"]==1:a["equality_yes"]+=1
    write(out/"coverage.csv",[dict(product=k[0],contract_date=k[1],**{n:a[n] for n in ("contracts","pairs","binary","not_initial_city","incomplete_hours","missing_binary_payout","inclusive_match","inclusive_mismatch","threshold_equality","equality_yes")}) for k,a in sorted(agg.items())])
    print("Daily roster:",len(summaries),"products:",len({r["product"] for r in summaries}),"five-city candidate marks:",len(marks),"complete city-days:",len(ex),"diagnostic inclusive matches:",sum(r["diagnostic"]=="inclusive_match" for r in summaries),"mismatches:",sum(r["diagnostic"]=="inclusive_mismatch" for r in summaries))
    print("Diagnostic only: verify direct daily resolution schema and contract terms before scoring.")
if __name__=="__main__":main()
