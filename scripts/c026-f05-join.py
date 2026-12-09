"""C026 assessment-only exact-key join; no training."""
import csv,datetime as dt,math,pathlib,sys,collections
site,control_path,out_path=sys.argv[1:]
assert site in ("KSEA","KORD")
root=pathlib.Path("results/C026")
epoch=dt.datetime(2000,1,1,tzinfo=dt.timezone.utc)
def minute(s):return int((dt.datetime.fromisoformat(s.replace("Z","+00:00"))-epoch).total_seconds()/60)
def rows(p):
    with open(p,newline="") as f:yield from csv.DictReader(f)
def num(s):
    x=float(s);assert math.isfinite(x);return x
obs={}
keys={int(r["origin_minutes_since_2000"]) for r in rows(root/"f02-station-keys"/f"{site}.csv") if r["partition"]=="assessment"}
for r in rows(control_path):
    assert r["station"]==site
    k=int(r["origin"]),int(r["horizon"])
    assert k not in obs and k[0] in keys and 1<=k[1]<=24
    obs[k]=("assessment",num(r["last_c"]),num(r["target_c"]))
assert len(obs)==24*len(keys)==24*{"KSEA":6521,"KORD":6401}[site]
raw={};mos={}
for p in sorted((root/"f02-raw").glob("shard-*/points.csv")):
    for r in rows(p):
        if r["station"]!=site:continue
        k=r["product"],int(r["cycle"]),int(r["lead_hours"])
        assert k not in raw;raw[k]=num(r["temperature_c"])
for p in sorted((root/"f02-mos").glob("shard-*/*.normalized.csv"))+sorted((root/"f01-mos").glob("*.normalized.csv")):
    for r in rows(p):
        if r["station"]!=site or not r["temperature_c"]:continue
        k=r["model"],minute(r["init_utc"]),int(r["lead_hours"])
        assert k not in mos;mos[k]=num(r["temperature_c"])
counts=collections.Counter()
with open(out_path,"w",newline="") as f:
    w=csv.writer(f);w.writerow(["track","model","partition","origin","horizon","forecast_c","last_c","target_c"])
    for track in ("raw","dense-hourly","dense-native"):
        seen=set()
        for r in rows(root/"f02-cohort"/(track+".csv")):
            if r["station"]!=site or r["partition"]!="assessment":continue
            o,h=int(r["origin"]),int(r["horizon"])
            assert (o,h) not in seen;seen.add((o,h))
            part,last,y=obs[o,h];assert part==r["partition"]
            if track=="raw":
                c,l=int(r["cycle"]),int(r["model_lead"])
                a,b=[raw[m,c,l] for m in ("noaa-hrrr-forecast-48-hour","noaa-gfs-forecast")]
                models={"HRRR":a,"GFS":b,"mean":(a+b)/2}
            else:
                a=mos["LAV",int(r["lav_init"]),int(r["lav_lead"])]
                models={"LAV":a}
                if track=="dense-native":
                    b=mos["NBS",int(r["nbs_init"]),int(r["nbs_lead"])]
                    models.update(NBS=b,mean=(a+b)/2)
            for model,p in models.items():
                w.writerow([track,model,part,o,h,p,last,y])
                counts[track,model,part]+=1
expected={"KSEA":{"raw":27*24,"dense-hourly":6515*24,"dense-native":52162},"KORD":{"raw":27*24,"dense-hourly":6395*24,"dense-native":51202}}[site]
for (track,model,part),n in sorted(counts.items()):
    assert part=="assessment" and n==expected[track]
    print(site,track,model,part,n,sep=",")
assert len(counts)==7
