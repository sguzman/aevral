"""Independent S04/C028 key and feature audit. No fitting, no new downloads.

Usage: python3 scripts/c028-audit-ingest.py RECONCILED COHORT [INGEST_OUTPUT]
Without INGEST_OUTPUT, checks S04 coverage and exact keys independently.
"""
import csv,json,math,pathlib,sys
from collections import Counter,defaultdict
from datetime import datetime,timezone
from decimal import Decimal,localcontext
from zoneinfo import ZoneInfo
src=pathlib.Path(sys.argv[1]);cohort=pathlib.Path(sys.argv[2])
def rows(p):
    with p.open(newline="") as f:yield from csv.DictReader(f)
def mi(s):
    y,m=map(int,s[:7].split("-"));assert 1<=m<=12;return 12*y+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def utc(i):return datetime(i//12,i%12+1,1,tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).isoformat()
def key(r):return (r["target"],r["origin_et_month"],int(r["horizon"]))
def partition(o):
    for end,part,fold in [("2012-01","train",""),("2015-01","development","D1"),("2017-01","development","D2"),("2019-01","development","D3"),("2021-01","gap","")]:
        if o<mi(end):return part,fold
    return "assessment",""
levels=defaultdict(dict)
for r in rows(src/"vintage-panel.csv"):
    s=r["series"];v=mi(r["vintage_month"]);t=mi(r["reference_month"])
    assert t<v and r["conservative_available_et_date"]==fmt(v+1)+"-01"
    k=(s,v);assert t not in levels[k];levels[k][t]=Decimal(r["index_level"])
assert sum(map(len,levels.values()))==491790
targets={(r["target"],mi(r["reference_month"])):r for r in rows(src/"candidate-targets.csv")}
assert len(targets)==674
seen={}
for r in rows(cohort/"monthly-cohort.csv"):
    k=key(r);assert k not in seen;seen[k]=r
counts=Counter();exclusions=Counter();expected={}
for name in ("PCPI","PCPIX"):
    target=name+"_SA_FIRST_VINTAGE_MOM"
    for o in range(mi("2000-01"),mi("2026-10")+1):
        p,f=partition(o);history=levels[(name,o-1)]
        mask="".join("1" if t in history and t-1 in history else "0" for t in range(o-2,o-14,-1))
        for h in (1,3,6,12,24):
            t=o+h-1;k=(target,fmt(o),h);label=targets.get((target,t))
            if label is None or label["status"]!="matched":
                exclusions[(target,h,p,"outside_archive" if label is None else label["status"])]+=1;continue
            if "1" not in mask:exclusions[(target,h,p,"no_lag_support")]+=1;continue
            assert k in seen
            r=seen[k]
            assert r["origin_utc"]==utc(o) and r["reference_month"]==fmt(t)
            assert r["target_available_et_date"]==label["conservative_available_et_date"]==fmt(t+2)+"-01"
            assert r["source_vintage"]==fmt(o-1) and r["partition"]==p and r["development_fold"]==f
            assert r["lag_mask_newest_first"]==mask
            if p=="development":assert t+2<=mi("2021-01")
            expected[k]=(r,history,label)
            counts[(target,h,p)]+=1
assert set(expected)==set(seen)
assert counts==Counter({(r["target"],int(r["horizon"]),r["partition"]):int(r["eligible_origins"]) for r in rows(cohort/"coverage.csv")})
assert exclusions==Counter({(r["target"],int(r["horizon"]),r["partition"],r["reason"]):int(r["origins"]) for r in rows(cohort/"exclusions.csv")})
elig=list(rows(cohort/"fit-eligibility.csv"));assert len(elig)==40
for r in elig:
    n=sum(k[0]==r["target"] and k[2]==int(r["horizon"]) and k[1]<r["cutoff_et_month"] and mi(x[0]["target_available_et_date"])<=mi(r["cutoff_et_month"]) and x[0]["partition"]!="assessment" for k,x in expected.items())
    assert n==int(r["maximum_matured_training_rows"])
print(f"PASS independent S04 audit: {len(expected)} unique keys; coverage, exclusions, UTC and maturity counts exact")
if len(sys.argv)==4:
    out=pathlib.Path(sys.argv[3]);actual={};withheld=0
    for filename,is_assess in [("preassessment.csv",False),("assessment-features.csv",True)]:
        for r in rows(out/filename):
            k=key(r);assert k not in actual and k in expected
            srcrow,hist,label=expected[k];o=mi(k[1])
            assert all(r[field]==value for field,value in srcrow.items())
            assert (srcrow["partition"]=="assessment")==is_assess
            assert ("actual_pp" in r)!=is_assess
            if not is_assess:
                assert mi(srcrow["target_available_et_date"])<=mi("2021-01")
                assert math.isclose(float(r["actual_pp"]),float(label["index_derived_mom_pp"]),rel_tol=1e-12,abs_tol=1e-12)
            with localcontext() as ctx:
                ctx.prec=40
                for lag in range(2,38):
                    t=o-lag;value=r[f"lag{lag}"]
                    if t not in hist or t-1 not in hist:assert value==""
                    else:
                        g=100*(hist[t]/hist[t-1]-1)
                        assert math.isclose(float(value),float(g),rel_tol=1e-12,abs_tol=1e-12)
            actual[k]=r
    for k,(r,_,_) in expected.items():
        if r["partition"]=="gap" and mi(r["target_available_et_date"])>mi("2021-01"):
            assert k not in actual;withheld+=1
        else:assert k in actual
    print(f"PASS independent B00 audit: {len(actual)} rows; {withheld} immature gap rows withheld; all 36 lag slots independently replayed; assessment outcomes absent")
