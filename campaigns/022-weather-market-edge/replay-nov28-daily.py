#!/usr/bin/env python3
"""Isolated payout validation and replay; fixture outputs are never evidence."""
import csv, datetime as dt, math, re, shutil, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/"results/C022"
SCRIPTS=Path(__file__).resolve().parent
DAY="2026-11-28"
TICKERS={"LAS":"las_vegas","LAX":"los_angeles","MIA":"miami","LGA":"new_york_city","SFO":"san_francisco"}
UTC=dt.timezone.utc
def read(p):
    with p.open(newline="") as f:
        r=csv.DictReader(f); return r.fieldnames,list(r)
def write(p,fields,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def run(script,*args,cwd):
    subprocess.run(["node",str(SCRIPTS/script),*map(str,args)],cwd=cwd,check=True)
def parity(a,b,keys,allow_extra=False):
    fields,old=read(a); fields2,new=read(b);assert fields==fields2
    index={tuple(r[k] for k in keys):r for r in new};assert len(index)==len(new)
    assert len(old)<=len(new) if allow_extra else len(old)==len(new)
    for r in old:
        x=index.pop(tuple(r[k] for k in keys))
        for k in fields:
            if k=="log_loss":assert abs(float(r[k])-float(x[k]))<=1e-12
            else:assert r[k]==x[k],(k,r,x)
    return list(index.values())
def main():
    mode,price_arg,out_arg=sys.argv[1:];assert mode in ("fixture","live")
    out=Path(out_arg).resolve();out.mkdir(parents=True,exist_ok=True)
    _,roster=read(SRC/"daily-extrema-discovery/roster.csv")
    _,labels=read(SRC/"daily-extrema-verified/daily-labels.csv")
    labels={(r["city"],r["kind"]):r for r in labels if r["local_date"]=="20261128"}
    assert len(labels)==10 and all(r["parity"]=="1" and r["complete"]=="1" for r in labels.values())
    locked={r["contract"]:r for r in roster if r["contract_date"]==DAY and r["city"]}
    assert len(locked)==73 and all(r["binary"]=="0" for r in locked.values())
    expected={}
    for k,r in locked.items():
        m=re.fullmatch(r"(UH|UL)(LAS|LAX|MIA|LGA|SFO)_112826_(-?\d+)",k)
        assert m and (r["kind"],r["city"],int(r["strike"]))==(m[1],TICKERS[m[2]],int(m[3]))
        zone=dt.timezone(dt.timedelta(hours=-5 if r["city"] in ("miami","new_york_city") else -8))
        expiry=dt.datetime(2026,11,29,0,45,tzinfo=zone)
        assert dt.datetime.fromisoformat(r["expiry"])==expiry
        y=int(labels[r["city"],r["kind"]]["resolution_f"])
        assert y==int(r["derived_f"])
        expected[k]=int(y>int(r["strike"]) if r["kind"]=="UH" else y<int(r["strike"]))
    def collect(prices):
        sides=defaultdict(dict); evidence=[]
        for r in prices:
            k=r["event_contract"]
            if k not in locked:continue
            assert r["date"]=="2026-11-29"
            assert dt.datetime.fromisoformat(r["expiration_date"])==dt.datetime.fromisoformat(locked[k]["expiry"])
            if r["settlement_price"] not in ("0.00","1.00"):continue
            side=r["subtype"];v=int(float(r["settlement_price"]))
            assert side in ("YES","NO")
            assert v==(expected[k] if side=="YES" else 1-expected[k]),("payout mismatch",k,side)
            assert side not in sides[k] or sides[k][side]==v
            sides[k][side]=v;evidence.append(r)
        return {k for k,v in sides.items() if set(v)=={"YES","NO"}},evidence
    if mode=="fixture":
        fields=["event_contract","subtype","expiration_date","date","settlement_price"]
        prices=[dict(event_contract=k,subtype=s,expiration_date=r["expiry"],date="2026-11-29",settlement_price=f"{expected[k] if s=='YES' else 1-expected[k]:.2f}") for k,r in locked.items() for s in ("YES","NO")]
        broken=[dict(r) for r in prices];broken[0]["settlement_price"]=f"{1-float(broken[0]['settlement_price']):.2f}"
        try:collect(broken)
        except AssertionError:pass
        else:raise AssertionError("corrupt payout accepted")
        assert len(collect(prices[1:])[0])==72
    else:
        fields,prices=read(Path(price_arg))
    eligible,evidence=collect(prices)
    markfields,oldmarks=read(SRC/"daily-extrema-verified/verified-marks.csv")
    _,candidates=read(SRC/"daily-extrema-discovery/candidate-marks.csv")
    new=[]
    for r in candidates:
        if r["contract"] not in eligible:continue
        k=r["contract"];base=locked[k]
        assert r["contract_date"]==DAY and r["city"]==base["city"] and r["kind"]==base["kind"]
        assert r["yes_payout"]=="" and r["diagnostic"]=="missing_binary_payout"
        assert int(r["derived_f"])==int(base["derived_f"])
        stamp=dt.datetime.fromisoformat(r["mark_time"]).timestamp()
        cut=int(r["cutoff_utc_s"])
        assert cut-1800<=stamp<=cut
        assert 0<=float(r["yes_mark"])<=1 and 0<=float(r["no_mark"])<=1 and abs(float(r["yes_mark"])+float(r["no_mark"])-1)<1e-9
        new.append(dict(r,yes_payout=str(expected[k]),diagnostic="strict_payout_match",strict_verified="1"))
    assert len({(r["contract"],r["cutoff_local_hour"]) for r in new})==len(new)
    early=sum(r["cutoff_local_hour"] in ("0","6","12") for r in new)
    if mode=="fixture":assert len(eligible)==73 and len(new)==44 and early>0
    print(mode,"binary contracts",len(eligible),"new marks",len(new),"early marks",early)
    write(out/"coverage.csv",["mode","roster","binary_verified","marks","early_marks"],[dict(mode=mode,roster=len(locked),binary_verified=len(eligible),marks=len(new),early_marks=early)])
    if mode=="live":
        write(out/"source-payouts.csv",fields,evidence)
        write(out/"verified-marks.csv",markfields,new)
    if not early:return
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp); root=work/"results/C022";root.mkdir(parents=True)
        for name in ("nov28-check","daily-extrema-verified","daily-hrrr","daily-extrema-baseline"):
            shutil.copytree(SRC/name,root/name)
        write(root/"daily-extrema-verified/verified-marks.csv",markfields,oldmarks+new)
        run("daily-extrema-baseline.mjs",root/"daily-extrema-baseline",cwd=work)
        run("score-daily-hrrr.mjs",root/"replay",cwd=work)
        for name in ("daily-extrema-baseline","daily-hrrr-score"):
            dest=root/("replay" if name=="daily-hrrr-score" else name)
            parity(SRC/name/"physical.csv",dest/"physical.csv",["city","day","hour","kind","model"])
            extra=parity(SRC/name/"market.csv",dest/"market.csv",["contract","hour","model"],True)
            assert all(r["day"]=="28" for r in extra)
            assert len(extra)==(49*early if name=="daily-hrrr-score" else 25*len(new))
            if name=="daily-hrrr-score":
                fields,_=read(dest/"market.csv")
                write(work/"new-market.csv",fields,extra)
        run("audit-frozen-daily.mjs",work/"new-market.csv",work/"audit","nov28",cwd=work)
        if mode=="live":
            shutil.copyfile(work/"new-market.csv",out/"market.csv")
            shutil.copytree(work/"audit",out/"audit",dirs_exist_ok=True)
    print("Exact prior physical/probability parity; only bounded log-loss rounding allowed; zero executable positions.")
if __name__=="__main__":main()
