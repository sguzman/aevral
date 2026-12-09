"""C026 pre-score forecast key join; never opens station observation values."""
import bisect,csv,datetime as dt,pathlib,collections,math
root=pathlib.Path("results/C026")
out=root/"f02-cohort";out.mkdir(exist_ok=True)
epoch=dt.datetime(2000,1,1,tzinfo=dt.timezone.utc)
def minute(s):
    t=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    n=(t-epoch).total_seconds()/60
    assert n.is_integer()
    return int(n)
def rows(p):
    with p.open(newline="") as f: yield from csv.DictReader(f)
sites=("KSEA","KORD");parts=("train","dev","assessment")
station={}
for site in sites:
    for r in rows(root/"f02-station-keys"/f"{site}.csv"):
        assert r["station"]==site and r["partition"] in parts
        k=site,int(r["origin_minutes_since_2000"])
        assert k not in station;station[k]=r["partition"]
raw={}
for p in sorted((root/"f02-raw").glob("shard-*/points.csv")):
    for r in rows(p):
        k=r["product"],r["station"],int(r["cycle"]),int(r["lead_hours"])
        assert k not in raw
        raw[k]=bool(r["temperature_c"]) and math.isfinite(float(r["temperature_c"]))
assert len(raw)==29600
mos=collections.defaultdict(dict)
for p in sorted((root/"f02-mos").glob("shard-*/*.normalized.csv"))+sorted((root/"f01-mos").glob("*.normalized.csv")):
    for r in rows(p):
        i,v=minute(r["init_utc"]),minute(r["valid_utc"])
        assert v-i==60*int(r["lead_hours"])
        run=mos[r["model"],r["station"]].setdefault(i,{})
        assert v not in run
        run[v]=bool(r["temperature_c"]) and math.isfinite(float(r["temperature_c"]))
assert sum(len(v) for x in mos.values() for v in x.values())==979118
inits={k:sorted(v) for k,v in mos.items()}
def choose(model,site,o):
    k=model,site; seq=inits[k];j=bisect.bisect_right(seq,o-360)-1
    # The oldest possible useful init is bounded by the maximum native horizon.
    # Derive this from the archive rather than assuming constant cadence.
    while j>=0 and seq[j]>=o-max_age[k]:
        i=seq[j];run=mos[k][i]
        native={h:run[o+60*h] for h in range(1,25) if o+60*h in run}
        if native:return i,native
        j-=1
    return None,{}
max_age={k:max(v-i for i,run in runs.items() for v in run) for k,runs in mos.items()}
counts=collections.Counter()
def write(name,header):
    f=(out/name).open("w",newline="");w=csv.writer(f);w.writerow(header);return f,w
f,w=write("raw.csv",["station","partition","origin","cycle","init","horizon","model_lead"])
for r in rows(pathlib.Path("campaigns/026-noaa-forecast/F02-raw-cycles.csv")):
    label=r["partition"]
    assert label in ("train","2025","2026","boundary")
    if label=="boundary":continue
    part={"train":"train","2025":"dev","2026":"assessment"}[label]
    c=int(r["cycle"]);o=minute(r["origin_utc"]);i=minute(r["init_utc"]);age=int(r["age_hours"])
    assert o-i==60*age and 6<=age<=11
    for site in sites:
        counts["raw_possible",site,part]+=1
        if station.get((site,o))!=part:continue
        counts["raw_station",site,part]+=1
        if not all(raw[m,site,c,age+h] for m in ("noaa-hrrr-forecast-48-hour","noaa-gfs-forecast") for h in range(1,25)):continue
        counts["raw",site,part]+=1
        for h in range(1,25):w.writerow([site,part,o,c,i,h,age+h])
f.close()
for site in sites:
    assert [counts["raw_possible",site,p] for p in parts]==[134,36,29]
f,w=write("dense-hourly.csv",["station","partition","origin","horizon","lav_init","lav_lead"])
g,z=write("dense-native.csv",["station","partition","origin","horizon","lav_init","lav_lead","nbs_init","nbs_lead"])
for (site,o),part in sorted(station.items()):
    counts["station",site,part]+=1
    li,l=choose("LAV",site,o);ni,n=choose("NBS",site,o)
    counts["lav_finite_leads",site,part]+=sum(l.values())
    counts["nbs_finite_leads",site,part]+=sum(n.values())
    if len(l)==24 and all(l.values()):
        counts["dense_hourly",site,part]+=1
        for h in range(1,25):w.writerow([site,part,o,h,li,(o+60*h-li)//60])
    paired=[h for h in range(1,25) if l.get(h) and n.get(h)]
    if paired:
        counts["dense_native",site,part]+=1
        counts["dense_native_leads",site,part]+=len(paired)
        for h in paired:z.writerow([site,part,o,h,li,(o+60*h-li)//60,ni,(o+60*h-ni)//60])
f.close();g.close()
f,w=write("coverage.csv",["track","station","partition","count"])
tracks=("raw_possible","raw_station","raw","station","lav_finite_leads","nbs_finite_leads","dense_hourly","dense_native","dense_native_leads")
failed=[]
for site in sites:
    for part in parts:
        for track in tracks:w.writerow([track,site,part,counts[track,site,part]])
        for track in ("raw","dense_hourly","dense_native"):
            minimum=(60 if part=="train" else 10) if track=="raw" else (1000 if part=="train" else 100)
            if counts[track,site,part]<minimum:failed.append((track,site,part))
f.close()
(out/"gate.txt").write_text("PASS\n" if not failed else "BLOCKED "+repr(failed)+"\n")
print((out/"coverage.csv").read_text(),(out/"gate.txt").read_text())
