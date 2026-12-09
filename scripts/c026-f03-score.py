"""C026 F03 development-only matched scoring and frozen control parity."""
import csv,collections,datetime as dt,math,pathlib
root=pathlib.Path("results/C026")
out=root/"f03-dev";out.mkdir(exist_ok=True)
epoch=dt.datetime(2000,1,1,tzinfo=dt.timezone.utc)
def minute(s):return int((dt.datetime.fromisoformat(s.replace("Z","+00:00"))-epoch).total_seconds()/60)
def rows(p):
    with p.open(newline="") as f:yield from csv.DictReader(f)
def finite(x):
    v=float(x);assert math.isfinite(v);return v
sites=("KSEA","KORD")
controls={};regional={}
for site in sites:
    for r in rows(pathlib.Path("controls")/site/"controls.csv"):
        assert r["station"]==site
        k=site,int(r["origin"]),int(r["horizon"])
        assert k not in controls
        controls[k]=tuple(finite(r[x]) for x in ("target_c","last_c","daily_c","incumbent_c","ridge_c"))
    base=pathlib.Path("c025")/site
    for recipe,idx in (("incumbent-A",3),("ridge-A",4),("ridge-C",None)):
        count=0
        for r in rows(base/(recipe+".predictions.csv")):
            assert r["station"]==site
            k=site,int(r["origin"]),int(r["lead"])
            if k not in controls:continue
            c=controls[k];assert abs(finite(r["target_c"])-c[0])<1e-10
            p=finite(r["prediction_c"])
            if idx is not None:assert abs(p-c[idx])<1e-9
            else:
                assert k not in regional;regional[k]=p
            count+=1
        assert count==24*({"KSEA":7998,"KORD":7712}[site])
        print("parity",site,recipe,count)
assert len(controls)==377040
raw={}
for p in sorted((root/"f02-raw").glob("shard-*/points.csv")):
    for r in rows(p):
        k=r["product"],r["station"],int(r["cycle"]),int(r["lead_hours"])
        assert k not in raw
        raw[k]=finite(r["temperature_c"]) if r["temperature_c"] else None
mos={}
for p in sorted((root/"f02-mos").glob("shard-*/*.normalized.csv"))+sorted((root/"f01-mos").glob("*.normalized.csv")):
    for r in rows(p):
        if r["temperature_c"]:
            k=r["model"],r["station"],minute(r["init_utc"]),int(r["lead_hours"])
            assert k not in mos
            mos[k]=finite(r["temperature_c"])
metrics=collections.defaultdict(lambda:[0,0.,0.,0.])
counts=collections.Counter()
def add(track,site,model,err):
    a=metrics[track,site,model];a[0]+=1;a[1]+=abs(err);a[2]+=err*err;a[3]+=err
def score(track,k,preds,w):
    site,o,h=k
    y,last,daily,inc,ridge=controls[k]
    models={"persistence":last,"daily":daily,"incumbent":inc,"ridge":ridge,**preds}
    for m,p in models.items():
        assert math.isfinite(p);add(track,site,m,p-y)
        w.writerow([track,site,o,h,m,y,p])
    if k in regional:
        # Separate exact overlap, with all competitors rescored on same keys.
        for m,p in {**models,"regional":regional[k]}.items():add(track+"-regional-overlap",site,m,p-y)
    counts[track,site]+=1
with (out/"predictions.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["track","station","origin","horizon","model","target_c","prediction_c"])
    for r in rows(root/"f02-cohort/raw.csv"):
        if r["partition"]!="dev":continue
        site=r["station"];k=site,int(r["origin"]),int(r["horizon"]);c=int(r["cycle"]);l=int(r["model_lead"])
        a=raw["noaa-hrrr-forecast-48-hour",site,c,l];b=raw["noaa-gfs-forecast",site,c,l]
        score("raw",k,{"HRRR":a,"GFS":b,"mean":(a+b)/2},w)
    for r in rows(root/"f02-cohort/dense-hourly.csv"):
        if r["partition"]!="dev":continue
        site=r["station"];k=site,int(r["origin"]),int(r["horizon"])
        a=mos["LAV",site,int(r["lav_init"]),int(r["lav_lead"])]
        score("dense-hourly",k,{"LAV":a},w)
    for r in rows(root/"f02-cohort/dense-native.csv"):
        if r["partition"]!="dev":continue
        site=r["station"];k=site,int(r["origin"]),int(r["horizon"])
        a=mos["LAV",site,int(r["lav_init"]),int(r["lav_lead"])];b=mos["NBS",site,int(r["nbs_init"]),int(r["nbs_lead"])]
        score("dense-native",k,{"LAV":a,"NBS":b,"mean":(a+b)/2},w)
assert dict(counts)=={("raw","KSEA"):768,("raw","KORD"):768,("dense-hourly","KSEA"):191664,("dense-hourly","KORD"):184800,("dense-native","KSEA"):63972,("dense-native","KORD"):61684}
with (out/"metrics.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["track","station","model","targets","mae","rmse","bias"])
    for (t,s,m),(n,a,q,b) in sorted(metrics.items()):w.writerow([t,s,m,n,a/n,math.sqrt(q/n),b/n])
    for t,m in sorted({(t,m) for t,s,m in metrics}):
        a,b=[metrics[t,s,m] for s in sites];assert a[0] and b[0]
        w.writerow([t,"equal-city",m,a[0]+b[0],(a[1]/a[0]+b[1]/b[0])/2,math.sqrt((a[2]/a[0]+b[2]/b[0])/2),(a[3]/a[0]+b[3]/b[0])/2])
print((out/"metrics.csv").read_text())
