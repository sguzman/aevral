#!/usr/bin/env python3
"""Bounded NOAA HRRR index-only archive feasibility; no full GRIB downloads."""
import csv,hashlib,sys,time,re
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from datetime import datetime,timezone,timedelta
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
base="https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
# Four seasons across the frozen historical partitions, plus recent reference.
dates=["20230115","20230715","20240115","20240715","20250115","20250715","20261124"]
rows=[];fields=[]
for day in dates:
    for lead in (12,24,36):
        key=f"hrrr.{day}/conus/hrrr.t00z.wrfsfcf{lead:02d}.grib2.idx"
        url=f"{base}/{key}"
        try:
            with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=30) as r:
                raw=r.read(500001);assert len(raw)<=500000
                status=r.status;lm=r.headers.get("Last-Modified","")
        except HTTPError as e:
            raw=e.read(10000);status=e.code;lm=""
        except (URLError,TimeoutError) as e:
            raw=str(e).encode();status=0;lm=""
        rows.append([day,lead,url,status,len(raw),hashlib.sha256(raw).hexdigest(),lm,datetime.now(timezone.utc).isoformat()])
        if status==200:
            (out/f"{day}-f{lead:02d}.idx").write_bytes(raw)
            lines=raw.decode().splitlines()
            hits=[(i,line) for i,line in enumerate(lines) if ":TMP:2 m above ground:" in line]
            for i,line in hits:
                parts=line.split(":");start=int(parts[1]);end=int(lines[i+1].split(":")[1])-1 if i+1<len(lines) else -1
                fields.append([day,lead,parts[2],start,end,line])
        if status in (403,429,0):break
        time.sleep(1.2)
    if rows[-1][3] in (403,429,0):break
def write(name,header,data):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(data)
write("sources.csv",["init_date_utc","lead_hours","url","status","bytes","sha256","last_modified","retrieved_utc"],rows)
write("temperature_fields.csv",["init_date_utc","lead_hours","index_reference","byte_start","byte_end","index_record"],fields)
print("HRRR index feasibility:",len(rows),"requests",sum(r[3]==200 for r in rows),"HTTP200",len(fields),"temperature records; no GRIB payloads or verified availability timestamps.")
assert len(rows)==21 and all(r[3]==200 for r in rows)
assert len(fields)==21 and all(r[4]>=r[3] for r in fields)
