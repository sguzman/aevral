"""C026 pinned direct archive cost/point-parity pilot, no station outcomes."""
import csv, datetime as dt, hashlib, json, os, pathlib, subprocess, time, urllib.parse, urllib.request
import icechunk
import numpy as np
import zarr
product=os.environ["PRODUCT"]
spec={
 "noaa-hrrr-forecast-48-hour":("TZ0XF3MNF3ZW4NETP4J0",(49,1059,1799),("y","x"),(49,265,300)),
 "noaa-gfs-forecast":("6W2FZCEFX4QPSQCVKTT0",(209,721,1440),("latitude","longitude"),(105,121,121))
}
snapshot,shape,spatial,chunks=spec[product]
out=pathlib.Path("results/C026/f01")/product
out.mkdir(parents=True,exist_ok=True)
def counters():
    text=subprocess.check_output(["sudo","iptables","-w","-nvxL","C026_DIRECT"],text=True)
    rows=[line.split() for line in text.splitlines() if len(line.split())>2 and line.split()[2] in ("ACCEPT","DROP")]
    assert len(rows)==2 and [r[2] for r in rows]==["ACCEPT","DROP"]
    return [int(r[1]) for r in rows]
def epoch(value,units):
    unit,sep,base=units.partition(" since ")
    assert sep and unit in ("seconds","hours","minutes","days")
    origin=dt.datetime.fromisoformat(base.replace("Z","+00:00"))
    if origin.tzinfo is None:origin=origin.replace(tzinfo=dt.timezone.utc)
    return int(origin.timestamp())+int(value)*{"seconds":1,"minutes":60,"hours":3600,"days":86400}[unit]
start=counters()
url="https://stac.dynamical.org/"+product+"/collection.json"
with urllib.request.urlopen(url,timeout=30) as r:
    assert r.status==200
    raw=r.read(2*1024*1024+1)
    assert len(raw)<=2*1024*1024
(out/"collection.json").write_bytes(raw)
stac=json.loads(raw)
assert stac["id"]==product
asset=stac["assets"]["icechunk-https"]["href"]
assert urllib.parse.urlparse(asset).scheme=="https"
repo=icechunk.Repository.open(icechunk.http_storage(asset))
session=repo.readonly_session(snapshot_id=snapshot)
assert str(session.snapshot_id)==snapshot
root=zarr.open_group(store=session.store,mode="r")
a=root["temperature_2m"]
assert a.shape[1:]==shape and a.chunks==(1,*chunks)
assert a.attrs["units"]=="degree_Celsius"
coords={}
for name in ("init_time","lead_time",*spatial):
    c=root[name];v=np.asarray(c[:])
    assert v.ndim==1 and len(v)==a.shape[("init_time","lead_time",*spatial).index(name)]
    coords[name]=v
    np.save(out/(name+".npy"),v,allow_pickle=False)
init=np.array([epoch(v,root["init_time"].attrs["units"]) for v in coords["init_time"]],dtype=np.int64)
assert np.all(np.diff(init)==21600)
lead_unit=root["lead_time"].attrs["units"]
assert lead_unit in ("seconds","hours","minutes")
lead=coords["lead_time"]*{"seconds":1,"hours":3600,"minutes":60}[lead_unit]
assert np.array_equal(lead[:37],np.arange(37)*3600)
meta={"product":product,"snapshot":snapshot,"url":asset,"shape":list(a.shape),"chunks":list(a.chunks),"dtype":str(a.dtype),"attrs":dict(a.attrs),"coordinates":{n:dict(root[n].attrs) for n in coords},"initial_ingress":start,"metadata_ingress":counters()}
(out/"metadata.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")
ref=list(csv.DictReader(open("results/C026/f00-audit/point-temperature.csv")))
ref=[r for r in ref if r["product"]==product]
assert len(ref)==148
summary=[]
points=[]
for day in ("2024-01-15","2024-07-15"):
    when=dt.datetime.fromisoformat(day+"T00:00:00+00:00")
    ix=np.flatnonzero(init==int(when.timestamp()))
    assert len(ix)==1
    k=int(ix[0])
    for site in ("KSEA","KORD"):
        rows=[r for r in ref if r["station"]==site and r["init_utc"]==when.isoformat()]
        assert len(rows)==37 and [float(r["lead_hours"]) for r in rows]==list(range(37))
        i,j=int(rows[0]["i"]),int(rows[0]["j"])
        assert all((int(r["i"]),int(r["j"]))==(i,j) for r in rows)
        if product=="noaa-gfs-forecast":
            selected=(float(coords[spatial[0]][i]),float(coords[spatial[1]][j]))
            assert selected==({"KSEA":(47.5,-122.25),"KORD":(42.,-88.)}[site])
        else:
            g=list(csv.DictReader(open("results/C025/s01/geometry/grid.csv")))
            g=next(r for r in g if r["station"]==site)
            assert (i,j)==(int(g["iy"]),int(g["ix"]))
        before=counters();t=time.monotonic()
        values=np.asarray(a[k,0:37,i,j],dtype="<f4")
        elapsed=time.monotonic()-t;after=counters()
        assert values.shape==(37,) and np.isfinite(values).all()
        delta=float(np.max(np.abs(values.astype("f8")-np.array([float(r["temperature_c"]) for r in rows]))))
        raw=values.tobytes();key=f"{site}-{day}"
        (out/(key+".f32")).write_bytes(raw)
        summary.append([product,site,day,k,i,j,37,delta,after[0]-before[0],after[1]-before[1],elapsed,hashlib.sha256(raw).hexdigest()])
        with (out/"summary.csv").open("w") as f:
            w=csv.writer(f);w.writerow(["product","site","date","init_index","i","j","values","max_delta_c","accepted_ip_bytes","dropped_ip_bytes","seconds","sha256"]);w.writerows(summary)
        print("point",*summary[-1],sep=",",flush=True)
        assert delta<=1e-5 and after[1]==before[1]
        for h,v in enumerate(values):
            points.append([product,site,when.isoformat(),h,(when+dt.timedelta(hours=h)).isoformat(),float(v)])
assert len(points)==148
with (out/"points.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["product","site","init_utc","lead_hours","valid_utc","temperature_c"]);w.writerows(points)
end=counters()
print(f"direct_gate,{product},{len(points)},{end[0]-start[0]},{end[1]-start[1]}",flush=True)
