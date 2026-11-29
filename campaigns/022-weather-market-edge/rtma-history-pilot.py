#!/usr/bin/env python3
"""Bounded retrospective NOAA RTMA grid extraction with explicit availability metadata."""
import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import importlib.util
import math
import tempfile
from pathlib import Path
import eccodes

spec=importlib.util.spec_from_file_location("guidance",Path(__file__).with_name("acquire-verify-guidance.py"))
guidance=importlib.util.module_from_spec(spec)
spec.loader.exec_module(guidance)
UTC=dt.timezone.utc

def read(p):
    with open(p,newline="") as f: return list(csv.DictReader(f))

def write(p,rows):
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)

def extract(t,points,official):
    day=t.strftime("%Y%m%d"); hour=t.hour
    epoch=int(t.timestamp())
    url=f"{guidance.RTMA_BASE}/rtma2p5.{day}/rtma2p5.t{hour:02d}z.2dvaranl_ndfd.grb2_wexp"
    with tempfile.TemporaryDirectory() as tmp:
        idx, _=guidance.fetch(url+".idx")
        start,end,record=guidance.index_range(idx,"2 m above ground","anl")
        pub,size=guidance.head_metadata(url)
        if end>=size or pub<t: raise ValueError("inconsistent source metadata")
        message=Path(tmp)/"tmp.grib2"
        digest=guidance.download_range(url,start,end,message)
        # Recheck metadata to detect an object change during retrieval.
        if guidance.head_metadata(url)!=(pub,size):
            raise ValueError("object metadata changed during acquisition")
        expected={"shortName":"2t","typeOfLevel":"heightAboveGround","level":2,
            "dataDate":int(day),"dataTime":hour*100,"forecastTime":0,
            "validityDate":int(day),"validityTime":hour*100,"gridType":"lambert",
            "numberOfPoints":2345*1597,"Nx":2345,"Ny":1597}
        gid=guidance.decode_identity(message,expected)
        try:
            values=eccodes.codes_get_array(gid,"values")
            rows=[]
            for p in points:
                city=p["city"];i=int(p["ndfd_i"]);j=int(p["ndfd_j"]);k=j*2345+i
                kelvin=float(values[k])
                if not math.isfinite(kelvin) or not 180<=kelvin<=340:
                    raise ValueError("invalid point temperature")
                f=(kelvin-273.15)*1.8+32; rounded=guidance.round_away(f)
                ref=official.get((city,epoch))
                ref_pub=int(ref["published_utc_s"]) if ref else None
                match=ref is not None and int(ref["F_rounded"])==rounded
                raw_match=ref is not None and abs(kelvin-int(ref["kelvin_cent"])/100)<0.005001
                # S3 last-modified is a conservative archive availability proxy,
                # not proof of exchange first publication. Preserve both clocks.
                available=max(int(pub.timestamp()),ref_pub or 0)
                rows.append(dict(city=city,valid_utc_s=epoch,archive_last_modified_utc_s=int(pub.timestamp()),
                    exchange_published_utc_s=ref_pub if ref else "",available_no_earlier_than_utc_s=available,
                    kelvin=f"{kelvin:.8f}",F_rounded=rounded,grid_i=i,grid_j=j,
                    official_rounded_match=int(match) if ref else "",official_raw_match=int(raw_match) if ref else ""))
        finally:
            eccodes.codes_release(gid)
        evidence=dict(valid_utc_s=epoch,url=url,index_sha256=hashlib.sha256(idx).hexdigest(),
            index_record=record,range_start=start,range_end=end,message_sha256=digest,
            object_bytes=size,last_modified_utc=pub.isoformat(),eccodes_version=eccodes.codes_get_api_version())
        return rows,evidence

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--points",required=True);p.add_argument("--observations",required=True)
    p.add_argument("--dates",nargs="+",required=True);p.add_argument("--out",required=True)
    args=p.parse_args()
    points=read(args.points);assert len(points)==5
    official={(r["city"],int(r["valid_utc_s"])):r for r in read(args.observations)}
    times=[dt.datetime.strptime(d,"%Y%m%d").replace(tzinfo=UTC,hour=h) for d in args.dates for h in range(24)]
    assert len(set(times))==len(times)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];evidence=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for rr,ev in pool.map(lambda t:extract(t,points,official),times):
            rows.extend(rr);evidence.append(ev)
    assert len(rows)==len(times)*5
    assert len({(r["city"],r["valid_utc_s"]) for r in rows})==len(rows)
    overlap=[r for r in rows if r["official_rounded_match"]!=""]
    mismatch=[r for r in overlap if r["official_rounded_match"]!=1 or r["official_raw_match"]!=1]
    write(out/"observations.csv",rows);write(out/"source-manifest.csv",evidence)
    print(f"fields={len(evidence)} city_hours={len(rows)} overlap={len(overlap)} mismatches={len(mismatch)}")
    if mismatch: raise ValueError("overlap parity failed; inspect evidence before expanding")
    if "20261124" in args.dates and len(overlap)<120: raise ValueError("expected 120 overlap rows")
    # Long or rewritten archive timestamps are not silently replaced by assumed lags.
    lags=[r["archive_last_modified_utc_s"]-r["valid_utc_s"] for r in rows]
    print(f"archive availability lag seconds min={min(lags)} max={max(lags)}")
    print("Physical history only, no historical market-rule equivalence claimed.")

if __name__=="__main__":
    main()
