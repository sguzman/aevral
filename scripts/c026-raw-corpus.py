"""Acquire a frozen eight-cycle shard, no observation labels or fits."""
import csv, datetime as dt, hashlib, json, os, pathlib, subprocess, time
import icechunk,numpy as np,zarr
root=pathlib.Path("results/C026")
shard=int(os.environ["SHARD"])
schedule=list(csv.DictReader(open("campaigns/026-noaa-forecast/F02-raw-cycles.csv")))
assert len(schedule)==200
rows=[r for r in schedule if int(r["shard"])==shard]
assert len(rows)==8
out=root/"f02-raw"/f"shard-{shard:02d}"
out.mkdir(parents=True,exist_ok=True)
def counters():
    t=subprocess.check_output(["sudo","iptables","-w","-nvxL","C026_RAW"],text=True)
    a=[l.split() for l in t.splitlines() if len(l.split())>2 and l.split()[2] in ("ACCEPT","DROP")]
    assert len(a)==2 and [r[2] for r in a]==["ACCEPT","DROP"]
    return [int(r[1]) for r in a]
def write(name,head,records):
    with (out/name).open("w") as f:
        w=csv.writer(f);w.writerow(head);w.writerows(records)
points=[];summary=[]
for product,sites,spatial in [
 ("noaa-hrrr-forecast-48-hour",{"KSEA":(112,277),"KORD":(387,1163)},("y","x")),
 ("noaa-gfs-forecast",{"KSEA":(170,231),"KORD":(192,368)},("latitude","longitude"))]:
    ref=root/"f01-evidence/48180574386"/product
    m=json.loads((ref/"metadata.json").read_text())
    repo=icechunk.Repository.open(icechunk.http_storage(m["url"]))
    sess=repo.readonly_session(snapshot_id=m["snapshot"])
    assert str(sess.snapshot_id)==m["snapshot"]
    z=zarr.open_group(store=sess.store,mode="r")
    a=z["temperature_2m"]
    assert list(a.shape)==m["shape"] and list(a.chunks)==m["chunks"] and a.attrs["units"]=="degree_Celsius"
    for key in ("init_time","lead_time",*spatial):
        vals=np.asarray(z[key][:])
        assert np.array_equal(vals,np.load(ref/(key+".npy"),allow_pickle=False))
    init=np.load(ref/"init_time.npy",allow_pickle=False)
    assert z["init_time"].attrs["units"]=="seconds since 1970-01-01"
    assert z["lead_time"].attrs["units"]=="seconds"
    assert np.array_equal(np.load(ref/"lead_time.npy",allow_pickle=False)[:37],np.arange(37)*3600)
    for r in rows:
        when=dt.datetime.fromisoformat(r["init_utc"].replace("Z","+00:00"))
        idx=np.flatnonzero(init==int(when.timestamp()))
        assert len(idx)==1
        k=int(idx[0])
        for site,(i,j) in sites.items():
            before=counters();t=time.monotonic()
            v=np.asarray(a[k,:37,i,j],dtype="<f4")
            elapsed=time.monotonic()-t;after=counters()
            assert v.shape==(37,) and not np.isinf(v).any()
            assert np.all((v[np.isfinite(v)]>=-100)&(v[np.isfinite(v)]<=70))
            raw=v.tobytes();name=f"{product}-{site}-{r['cycle']}.f32"
            (out/name).write_bytes(raw)
            summary.append([product,m["snapshot"],site,r["cycle"],r["init_utc"],k,i,j,37,int(np.isfinite(v).sum()),after[0]-before[0],after[1]-before[1],elapsed,hashlib.sha256(raw).hexdigest()])
            for h,x in enumerate(v):
                points.append([product,site,r["cycle"],r["init_utc"],h,(when+dt.timedelta(hours=h)).isoformat(),float(x) if np.isfinite(x) else ""])
            write("summary.csv",["product","snapshot","station","cycle","init_utc","init_index","i","j","values","finite","accepted_ip_bytes","dropped_ip_bytes","seconds","sha256"],summary)
            write("points.csv",["product","station","cycle","init_utc","lead_hours","valid_utc","temperature_c"],points)
            print("raw_read",*summary[-1],sep=",",flush=True)
            assert after[1]==before[1]
assert len(summary)==32 and len(points)==1184
print("raw_gate",shard,len(summary),len(points),sum(int(r[9]) for r in summary),*counters(),sep=",",flush=True)
