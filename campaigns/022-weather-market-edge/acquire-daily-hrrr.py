#!/usr/bin/env python3
"""Fixed-cycle causal HRRR trajectory acquisition for early daily extremes."""
import argparse,csv,datetime as dt,hashlib,importlib.util,math,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import eccodes
spec=importlib.util.spec_from_file_location("guidance",Path(__file__).with_name("acquire-verify-guidance.py"))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
UTC=dt.timezone.utc
# These synoptic cycles have extended hourly horizons. Freeze before scoring.
CYCLES={0:0,6:6,12:12}
DAYS=(18,19,20,21,23,24,25,26,27,28,29,30)
def read(p):
    with open(p,newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    assert rows
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def one(task,points):
    local_day,h,cycle,lead=task
    target=cycle+dt.timedelta(hours=lead)
    day=cycle.strftime("%Y%m%d")
    url=f"{g.HRRR_BASE}/hrrr.{day}/conus/hrrr.t{cycle.hour:02d}z.wrfsfcf{lead:02d}.grib2"
    idx,_=g.fetch(url+".idx")
    lo,hi,record=g.index_range(idx,"2 m above ground",f"{lead} hour fcst")
    pub,size=g.head_metadata(url)
    assert pub>=cycle and hi<size
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"hrrr.grib2";digest=g.download_range(url,lo,hi,p)
        assert g.head_metadata(url)==(pub,size)
        gid=g.decode_identity(p,{"shortName":"2t","typeOfLevel":"heightAboveGround","level":2,
            "dataDate":int(day),"dataTime":cycle.hour*100,"forecastTime":lead,
            "validityDate":int(target.strftime("%Y%m%d")),"validityTime":target.hour*100})
        try:
            rows=[]
            for pt in points:
                city=pt["city"];offset=5 if city in ("miami","new_york_city") else 8
                cutoff=dt.datetime(2026,11,local_day,h,tzinfo=UTC)+dt.timedelta(hours=offset,minutes=-30)
                n=eccodes.codes_grib_find_nearest(gid,float(pt["latitude"]),float(pt["longitude"]))[0]
                k=float(n["value"]);dist=float(n["distance"])
                assert math.isfinite(k) and 180<=k<=340 and 0<=dist<=5
                rows.append(dict(city=city,local_day=local_day,cutoff_local_hour=h,feature_cutoff_utc_s=int(cutoff.timestamp()),
                    cycle_utc_s=int(cycle.timestamp()),lead=lead,target_utc_s=int(target.timestamp()),
                    archive_published_utc_s=int(pub.timestamp()),forecast_f=f"{(k-273.15)*1.8+32:.8f}",
                    grid_lat=f"{n['lat']:.8f}",grid_lon=f"{n['lon']:.8f}",distance_km=f"{dist:.6f}",
                    available_at_cutoff=int(pub<=cutoff)))
        finally:eccodes.codes_release(gid)
    return rows,dict(local_day=local_day,cutoff_local_hour=h,cycle_utc_s=int(cycle.timestamp()),
        lead=lead,target_utc_s=int(target.timestamp()),url=url,index_sha256=hashlib.sha256(idx).hexdigest(),
        index_record=record,range_start=lo,range_end=hi,message_sha256=digest,object_bytes=size,
        last_modified_utc=pub.isoformat(),eccodes_version=eccodes.codes_get_api_version())
def main():
    p=argparse.ArgumentParser();p.add_argument("--points",required=True);p.add_argument("--days",nargs="+",type=int,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    pts=read(a.points);assert len(pts)==5 and len(set(a.days))==len(a.days) and all(d in DAYS for d in a.days)
    tasks=[(d,h,dt.datetime(2026,11,d,cycle,tzinfo=UTC),lead)
           for d in a.days for h,cycle in CYCLES.items() for lead in range(1,32-cycle)]
    # Last target is 07Z following day (23 PST); 31/25/19 leads.
    assert len(tasks)==75*len(a.days)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];manifest=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r,m in pool.map(lambda t:one(t,pts),tasks):rows.extend(r);manifest.append(m)
    assert len(rows)==5*len(tasks) and len(manifest)==len(tasks)
    assert len({(r["city"],r["local_day"],r["cutoff_local_hour"],r["lead"]) for r in rows})==len(rows)
    write(out/"forecasts.csv",rows);write(out/"source-manifest.csv",manifest)
    print(f"fields={len(manifest)} city point values={len(rows)} available at feature cutoff={sum(r['available_at_cutoff'] for r in rows)}")
if __name__=="__main__":main()
