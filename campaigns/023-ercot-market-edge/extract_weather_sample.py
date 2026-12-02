#!/usr/bin/env python3
"""Bounded HRRR single-field range extraction and fixed-location feasibility."""
import csv,hashlib,math,re,sys,time
from pathlib import Path
from datetime import datetime,timedelta,timezone
from urllib.request import Request,urlopen
import eccodes as ec
src=Path("results/C023/weather-index-probe")
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
# Fixed geographic proxy points, not fitted weather-zone weights.
points=[("houston",29.76,-95.37),("dallas",32.78,-96.80),("austin",30.27,-97.74),("san_antonio",29.42,-98.49),("midland",31.997,-102.078),("abilene",32.45,-99.73),("corpus_christi",27.80,-97.40),("tyler",32.35,-95.30)]
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
sources=[];values=[];issues=[]
fields=read(src/"temperature_fields.csv")
assert len(fields)==21
for r in fields:
    day=r["init_date_utc"];lead=int(r["lead_hours"]);a=int(r["byte_start"]);b=int(r["byte_end"])
    url=f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{day}/conus/hrrr.t00z.wrfsfcf{lead:02d}.grib2"
    gid=None
    try:
        assert 0<b-a+1<=2_000_000
        with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0","Range":f"bytes={a}-{b}"}),timeout=60) as resp:
            assert resp.status==206,resp.status
            cr=resp.headers.get("Content-Range","")
            assert re.fullmatch(rf"bytes {a}-{b}/\d+",cr),cr
            raw=resp.read(b-a+2);assert len(raw)==b-a+1
            lm=resp.headers.get("Last-Modified","")
        sources.append([day,lead,url,a,b,len(raw),hashlib.sha256(raw).hexdigest(),lm,datetime.now(timezone.utc).isoformat()])
        assert raw[:4]==b"GRIB" and raw[-4:]==b"7777"
        assert int.from_bytes(raw[8:16],"big")==len(raw)
        gid=ec.codes_new_from_message(raw)
        assert ec.codes_get(gid,"edition")==2
        assert ec.codes_get(gid,"shortName")=="2t"
        assert ec.codes_get(gid,"typeOfLevel")=="heightAboveGround" and ec.codes_get(gid,"level")==2
        assert ec.codes_get(gid,"units")=="K"
        init=datetime.strptime(day,"%Y%m%d").replace(tzinfo=timezone.utc)
        valid=init+timedelta(hours=lead)
        assert ec.codes_get(gid,"dataDate")==int(day) and ec.codes_get(gid,"dataTime")==0
        assert ec.codes_get(gid,"validityDate")==int(valid.strftime("%Y%m%d")) and ec.codes_get(gid,"validityTime")==int(valid.strftime("%H%M"))
        batch=[]
        for name,lat,lon in points:
            nearest=ec.codes_grib_find_nearest(gid,lat,lon%360,npoints=1)[0]
            v=nearest["value"];distance=nearest["distance"]
            assert math.isfinite(v) and 200<v<340 and distance<=5,(name,v,distance)
            batch.append([day,lead,valid.isoformat(),name,lat,lon,nearest["lat"],nearest["lon"],distance,v,v-273.15])
        values.extend(batch)
    except Exception as e:
        issues.append([day,lead,type(e).__name__,str(e)]);break
    finally:
        if gid is not None:ec.codes_release(gid)
    time.sleep(1.2)
write("sources.csv",["init_date_utc","lead_hours","url","byte_start","byte_end","bytes","sha256","last_modified","retrieved_utc"],sources)
write("temperature.csv",["init_date_utc","lead_hours","valid_utc","location","requested_lat","requested_lon","grid_lat","grid_lon","distance_km","kelvin","celsius"],values)
write("issues.csv",["init_date_utc","lead_hours","kind","detail"],issues)
print("Weather range extraction:",len(sources),"fields",len(values),"point values",sum(r[5] for r in sources),"bytes",len(issues),"issues.")
assert len(sources)==21 and len(values)==168 and not issues
