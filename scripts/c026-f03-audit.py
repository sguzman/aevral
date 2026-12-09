"""Independent F03 metric audit, streaming frozen predictions; no new fits."""
import csv,math,collections,pathlib
root=pathlib.Path("results/C026")
base=pathlib.Path("restored")
expected={}
for name in ("raw","dense-hourly","dense-native"):
    with (root/"f02-cohort"/(name+".csv")).open() as f:
        for r in csv.DictReader(f):
            if r["partition"]=="dev":
                key=(name,r["station"],int(r["origin"]),int(r["horizon"]))
                assert key not in expected
                expected[key]=None
models={"raw":set("HRRR GFS mean incumbent ridge persistence daily".split()),"dense-hourly":set("LAV incumbent ridge persistence daily".split()),"dense-native":set("LAV NBS mean incumbent ridge persistence daily".split())}
acc=collections.defaultdict(lambda:[0,0.,0.,0.])
seen=collections.defaultdict(set)
with (base/"predictions.csv").open() as f:
    for r in csv.DictReader(f):
        t,s,o,h,m=r["track"],r["station"],int(r["origin"]),int(r["horizon"]),r["model"]
        k=t,s,o,h
        assert k in expected and m in models[t] and m not in seen[k]
        seen[k].add(m)
        y,p=float(r["target_c"]),float(r["prediction_c"])
        assert math.isfinite(y) and math.isfinite(p)
        assert expected[k] is None or expected[k]==y
        expected[k]=y
        e=p-y;a=acc[t,s,m];a[0]+=1;a[1]+=abs(e);a[2]+=e*e;a[3]+=e
assert len(seen)==len(expected)
assert all(v==models[k[0]] for k,v in seen.items())
checked=0
with (base/"metrics.csv").open() as f:
    for r in csv.DictReader(f):
        t,s,m=r["track"],r["station"],r["model"]
        if t.endswith("-regional-overlap"):continue
        if s=="equal-city":
            a,b=[acc[t,z,m] for z in ("KSEA","KORD")]
            n=a[0]+b[0];vals=[(a[1]/a[0]+b[1]/b[0])/2,math.sqrt((a[2]/a[0]+b[2]/b[0])/2),(a[3]/a[0]+b[3]/b[0])/2]
        else:
            n,a,q,b=acc[t,s,m];vals=[a/n,math.sqrt(q/n),b/n]
        assert n==int(r["targets"])
        assert all(math.isclose(v,float(r[k]),rel_tol=1e-11,abs_tol=1e-11) for v,k in zip(vals,("mae","rmse","bias")))
        checked+=1
assert checked==57
print("PASS",len(expected),sum(len(v) for v in seen.values()),checked)
