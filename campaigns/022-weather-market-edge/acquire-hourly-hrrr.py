#!/usr/bin/env python3
"""Acquire fixed three-hour HRRR guidance for C022, with archive-time guards."""
import argparse,csv,datetime as dt,hashlib,importlib.util,math,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import eccodes
spec=importlib.util.spec_from_file_location("guidance",Path(__file__).with_name("acquire-verify-guidance.py"))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
UTC=dt.timezone.utc
CT=dt.timezone(dt.timedelta(hours=-6))
def read(p):
    with open(p,newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    assert rows
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def one(target,points):
    cycle=target-dt.timedelta(hours=3)
    day=cycle.strftime("%Y%m%d")
    url=f"{g.HRRR_BASE}/hrrr.{day}/conus/hrrr.t{cycle.hour:02d}z.wrfsfcf03.grib2"
    idx,_=g.fetch(url+".idx")
    lo,hi,record=g.index_range(idx,"2 m above ground","3 hour fcst")
    pub,size=g.head_metadata(url)
    if pub<cycle or hi>=size:raise ValueError("invalid archive metadata")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"hrrr.grib2";digest=g.download_range(url,lo,hi,p)
        if g.head_metadata(url)!=(pub,size):raise ValueError("changed archive metadata")
        gid=g.decode_identity(p,{"shortName":"2t","typeOfLevel":"heightAboveGround","level":2,
            "dataDate":int(day),"dataTime":cycle.hour*100,"forecastTime":3,
            "validityDate":int(target.strftime("%Y%m%d")),"validityTime":target.hour*100})
        try:
            rows=[]
            for pt in points:
                n=eccodes.codes_grib_find_nearest(gid,float(pt["latitude"]),float(pt["longitude"]))[0]
                k=float(n["value"]);dist=float(n["distance"])
                if not math.isfinite(k) or not 180<=k<=340 or not 0<=dist<=5:
                    raise ValueError("invalid HRRR point")
                rows.append(dict(city=pt["city"],target_utc_s=int(target.timestamp()),cycle_utc_s=int(cycle.timestamp()),
                    archive_published_utc_s=int(pub.timestamp()),forecast_f=f"{(k-273.15)*1.8+32:.8f}",
                    grid_lat=f"{n['lat']:.8f}",grid_lon=f"{n['lon']:.8f}",distance_km=f"{dist:.6f}",
                    available_at_cutoff=int(pub<=target-dt.timedelta(minutes=30))))
        finally:eccodes.codes_release(gid)
    return rows,dict(target_utc_s=int(target.timestamp()),cycle_utc_s=int(cycle.timestamp()),url=url,
        index_sha256=hashlib.sha256(idx).hexdigest(),index_record=record,range_start=lo,range_end=hi,
        message_sha256=digest,object_bytes=size,last_modified_utc=pub.isoformat(),eccodes_version=eccodes.codes_get_api_version())
def main():
    p=argparse.ArgumentParser();p.add_argument("--points",required=True);p.add_argument("--days",nargs="+",type=int,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    pts=read(a.points);assert len(pts)==5
    ts=[dt.datetime(2026,11,d,h,tzinfo=CT).astimezone(UTC) for d in a.days for h in range(24)]
    assert len(ts)==len(set(ts)) and all(17<=d<=27 for d in a.days)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];manifest=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r,m in pool.map(lambda t:one(t,pts),ts):rows.extend(r);manifest.append(m)
    assert len(rows)==5*len(ts) and len(manifest)==len(ts)
    assert len({(r["city"],r["target_utc_s"]) for r in rows})==len(rows)
    write(out/"forecasts.csv",rows);write(out/"source-manifest.csv",manifest)
    print(f"fields={len(manifest)} point forecasts={len(rows)} available by cutoff={sum(r['available_at_cutoff'] for r in rows)}")
if __name__=="__main__":main()
