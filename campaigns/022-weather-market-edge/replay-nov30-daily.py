#!/usr/bin/env python3
"""Isolate Nov29 replay; exact prior row parity, no retuning."""
import csv, os, shutil, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SCRIPTS=Path(__file__).resolve().parent
SRC=ROOT/"results/C022"
def read(p):
    with p.open(newline="") as f:
        r=csv.DictReader(f);return r.fieldnames,list(r)
def write(p,fields,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def combine(dest,inputs,keys):
    fields=None;index={}
    for p in inputs:
        h,rows=read(p)
        if fields is None:fields=h
        assert fields==h
        for r in rows:
            k=tuple(r[x] for x in keys)
            assert k not in index or index[k]==r,(p,k,"conflicting observation")
            index[k]=r
    write(dest,fields,index.values())
def parity(old,new,keys):
    h,a=read(old);h2,b=read(new);assert h==h2
    idx={tuple(r[k] for k in keys):r for r in b};assert len(idx)==len(b)
    for r in a:
        x=idx.pop(tuple(r[k] for k in keys))
        for k in h:
            if k=="log_loss":assert abs(float(r[k])-float(x[k]))<=1e-12
            else:assert r[k]==x[k],(old,k,r,x)
    return list(idx.values())
def main():
    out=SRC/"nov30-daily-replay";out.mkdir(exist_ok=True)
    _,freshmarks=read(out/"verified-marks.csv")
    if not freshmarks:return
    env=dict(os.environ,C022_EXTEND_DAILY="30")
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);r=work/"results/C022";r.mkdir(parents=True)
        for name in ("nov28-check","daily-extrema-verified","daily-hrrr","daily-extrema-baseline"):
            shutil.copytree(SRC/name,r/name)
        ext=SRC/"daily-extension-verified"
        combine(r/"nov28-check/observations.csv",[SRC/"nov28-check/observations.csv",ext/"observations.csv"],["city","valid_utc_s"])
        combine(r/"daily-extrema-verified/daily-labels.csv",[SRC/"daily-extrema-verified/daily-labels.csv",ext/"daily-labels.csv"],["city","local_date","kind"])
        combine(r/"daily-extrema-verified/verified-marks.csv",[SRC/"daily-extrema-verified/verified-marks.csv",SRC/"nov28-daily-replay/verified-marks.csv",ext/"verified-marks.csv",out/"verified-marks.csv"],["contract","cutoff_local_hour"])
        shutil.copytree(SRC/"daily-extension-hrrr",r/"daily-hrrr/extension")
        for script,dest in [("daily-extrema-baseline.mjs",r/"daily-extrema-baseline"),("score-daily-hrrr.mjs",r/"replay")]:
            subprocess.run(["node",str(SCRIPTS/script),str(dest)],cwd=work,env=env,check=True)
        for name,dest in [("daily-extrema-baseline",r/"daily-extrema-baseline"),("daily-hrrr-score",r/"replay")]:
            extra=parity(SRC/name/"physical.csv",dest/"physical.csv",["city","day","hour","kind","model"])
            assert all(x["day"] in ("29","30") for x in extra)
            extra=parity(SRC/name/"market.csv",dest/"market.csv",["contract","hour","model"])
            assert all(x["day"] in ("28","29","30") for x in extra)
            if name=="daily-hrrr-score":
                h,_=read(dest/"market.csv")
                old28=[x for x in extra if x["day"]=="28"]
                p=work/"old28.csv";write(p,h,old28)
                assert not parity(SRC/"nov28-daily-replay/market.csv",p,["contract","hour","model"])
                p=work/"old29.csv";write(p,h,[x for x in extra if x["day"]=="29"])
                assert not parity(SRC/"daily-extension-replay/market.csv",p,["contract","hour","model"])
                fresh=[x for x in extra if x["day"]=="30"]
                assert len(fresh)==len(freshmarks)*49
                write(out/"market.csv",h,fresh)
        subprocess.run(["node",str(SCRIPTS/"audit-frozen-daily.mjs"),str(out/"market.csv"),str(out/"audit"),"nov30"],cwd=work,check=True)
        shutil.copyfile(r/"replay/coverage.csv",out/"coverage.csv")
        print("Verified prior physical and probability parity including Nov28 and Nov29; Nov30 marks x49 recipes; zero executable positions")
if __name__=="__main__":main()
