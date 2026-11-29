#!/usr/bin/env python3
"""Aggregate frozen Rust predictions with common event weighting."""
import csv, math, sys
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1])
def read(name):
    with (root/name).open(newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
    assert rows
    with (root/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def mean(xs):return sum(xs)/len(xs)
physical=read("physical-predictions.csv")
market=read("market-probabilities.csv")
cohort=read("cohort.csv")
res=read("calibration-residuals.csv")
models=sorted({r["model"] for r in physical})
assert len(models)==16 and len(cohort)==5
expected={r["city"]:r for r in cohort}
groups=defaultdict(list);seen=set()
for r in physical:
    t=int(r["target_utc_s"]);assert 1794268800<=t<1794787200
    assert int(r["latest_feature_pub"])<=t-1800 and int(r["origin_utc_s"])<t
    k=(r["city"],t,r["model"]);assert k not in seen;seen.add(k)
    assert abs(abs(float(r["point_f"])-float(r["actual_f"]))-float(r["mae_f"]))<2e-7
    assert float(r["crps_f"])>=-1e-8
    groups[r["city"],r["model"]].append(r)
for city in expected:
    subsets=[{r["target_utc_s"] for r in groups[city,m]} for m in models]
    assert all(s==subsets[0] for s in subsets)
    assert len(subsets[0])==int(expected[city]["test"])
phys=[]
for (city,m),a in sorted(groups.items()):
    phys.append(dict(city=city,model=m,n=len(a),mae_f=f"{mean([float(r['mae_f']) for r in a]):.8f}",
        crps_f=f"{mean([float(r['crps_f']) for r in a]):.8f}",coverage80=f"{mean([int(r['covered80']) for r in a]):.8f}"))
write("physical-metrics.csv",phys)
assert len(res)==sum(int(c["calibration"])*16 for c in cohort)
bycontract=defaultdict(list)
for r in market:
    t=int(r["target_utc_s"])
    assert int(r["latest_feature_pub"])<=t-1800 and int(r["origin_utc_s"])<t
    p=float(r["yes_probability"]);q=float(r["market_yes"]);y=int(r["outcome"])
    assert 0<=p<=1 and 0<=q<=1 and y in (0,1)
    bycontract[r["contract"]].append(r)
event=defaultdict(list)
for k,rows in bycontract.items():
    assert len(rows)==16 and {r["model"] for r in rows}==set(models)
    first=rows[0];city=first["city"];t=int(first["target_utc_s"])
    q=float(first["market_yes"]);y=int(first["outcome"])
    assert all((r["city"],int(r["target_utc_s"]),float(r["market_yes"]),int(r["outcome"]))==(city,t,q,y) for r in rows)
    pred={"market":q}
    for r in rows:
        name=r["model"];p=float(r["yes_probability"]);pred[name]=p
        for w in (.10,.25,.50):pred[f"{name}_pool_{w:.2f}"]=(1-w)*q+w*p
    for name,p in pred.items():
        event[city,t,name].append(((p-y)**2,-math.log(max(1e-6,p if y else 1-p))))
assert len(bycontract)==sum(int(c["market_contracts"]) for c in cohort)
agg=defaultdict(list)
for (city,t,name),a in event.items():
    v=(len(a),mean([x[0] for x in a]),mean([x[1] for x in a]))
    for scope,key in (("all","all"),("city",city),("city_hour",f"{city}:{(t//3600-6)%24:02d}")):
        agg[scope,key,name].append(v)
metrics=[dict(scope=s,key=k,model=m,events=len(a),contracts=sum(x[0] for x in a),
    brier=f"{mean([x[1] for x in a]):.8f}",log_loss=f"{mean([x[2] for x in a]):.8f}")
    for (s,k,m),a in sorted(agg.items())]
write("market-metrics.csv",metrics)
print(f"{len(physical)} physical predictions, {len(bycontract)} matched contracts, {len(models)} models, 65 market recipes; executable positions=0")
