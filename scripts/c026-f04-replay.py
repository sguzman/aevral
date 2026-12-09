"""Independently replay frozen F04 dev corrections, checking exact F03 keys.
No fitting: coefficients are read from permanent fit evidence.
"""
import csv,collections,math,pathlib,sys
root=pathlib.Path("results/C026")
base=pathlib.Path(sys.argv[1])
sites=("KSEA","KORD")
recipes={"raw":("HRRR","GFS","mean"),"dense-hourly":("LAV",),"dense-native":("LAV","NBS","mean")}
def rows(p):
    with open(p,newline="") as f:yield from csv.DictReader(f)
def near(a,b,tol=1e-9):
    assert math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=tol,rel_tol=tol),(a,b)
def features(o,h,p,last):
    t=o+60*h
    hour=math.tau*(t%1440)/1440
    year=math.tau*t/(365.2425*1440)
    return (1,h/24,p/20,last/20,(p-last)/20,math.sin(hour),math.cos(hour),math.sin(year),math.cos(year))
# Support counts are derived from frozen train keys, not fit logs.
support=collections.Counter()
for track in recipes:
    for r in rows(root/"f02-cohort"/(track+".csv")):
        if r["partition"]=="train":support[r["station"],track,int(r["horizon"])]+=1
lasts={}
for site in sites:
    for r in rows(base/"controls"/site/"controls.csv"):
        k=site,int(r["origin"]),int(r["horizon"])
        assert k not in lasts
        lasts[k]=(float(r["last_c"]),float(r["target_c"]))
# Store only NOAA reference rows. Direct predictions and targets must match F03 exactly.
reference={}
for r in rows(base/"f03"/"predictions.csv"):
    track,model=r["track"],r["model"]
    if model not in recipes[track]:continue
    k=r["station"],track,model,int(r["origin"]),int(r["horizon"])
    assert k not in reference
    reference[k]=(float(r["prediction_c"]),float(r["target_c"]))
metrics=collections.defaultdict(lambda:[0,0.,0.,0.])
total=0
for site in sites:
    d=base/"f04"/site
    permanent=root/"f04-dev"/site
    for name in ("parameters.csv","metrics.csv","fit-journal.csv","EVIDENCE.sha256","gate.txt"):
        assert (d/name).read_bytes()==(permanent/name).read_bytes(),name
    assert (d/"gate.txt").read_text().strip()=="PASS 14 fits; direct baseline metric parity"
    params=collections.defaultdict(dict)
    for r in rows(d/"parameters.csv"):
        t,m,a,j=r["track"],r["model"],r["algorithm"],int(r["index"])
        assert r["station"]==site and m in recipes[t] and a in ("bias","ridge")
        assert j not in params[t,m,a] and 0<=j<(24 if a=="bias" else 9)
        n=support[site,t,j+1] if a=="bias" else sum(support[site,t,h] for h in range(1,25))
        assert int(r["train_support"])==n
        v=float(r["coefficient"]);assert math.isfinite(v)
        params[t,m,a][j]=v
    assert len(params)==14 and all(len(v)==(24 if k[2]=="bias" else 9) for k,v in params.items())
    journal=collections.defaultdict(list)
    for r in rows(d/"fit-journal.csv"):
        assert r["station"]==site
        t,m,a=r["track"],r["model"],r["algorithm"]
        assert (t,m,a) in params
        assert int(r["train_targets"])==sum(support[site,t,h] for h in range(1,25))
        journal[t,m,a].append(r["status"])
    assert len(journal)==14 and all(v==["start","success"] for v in journal.values())
    for r in rows(d/"predictions.csv"):
        t,m,o,h=r["track"],r["model"],int(r["origin"]),int(r["horizon"])
        assert r["station"]==site and 1<=h<=24
        p,y=reference.pop((site,t,m,o,h));last,target=lasts[site,o,h]
        near(target,y);near(float(r["target_c"]),y);near(float(r["forecast_c"]),p)
        b=p+params[t,m,"bias"][h-1]
        w=params[t,m,"ridge"]
        z=p+math.fsum(w[j]*x for j,x in enumerate(features(o,h,p,last)))
        near(float(r["bias_c"]),b);near(float(r["ridge_c"]),z)
        for a,v in (("direct",p),("bias",b),("ridge",z)):
            e=v-y;q=metrics[site,t,m,a];q[0]+=1;q[1]+=abs(e);q[2]+=e*e;q[3]+=e
        total+=1
    seen=set()
    for r in rows(d/"metrics.csv"):
        k=site,r["track"],r["model"],r["algorithm"]
        assert k not in seen and r["station"]==site
        seen.add(k);n,a,q,b=metrics[k]
        assert n==int(r["targets"])
        for v,col in ((a/n,"mae"),(math.sqrt(q/n),"rmse"),(b/n,"bias")):near(v,float(r[col]))
    assert len(seen)==21
assert not reference and len(metrics)==42
print(f"PASS {total} NOAA rows; {total*2} corrected predictions; 42 metrics; 28 journaled fits")
