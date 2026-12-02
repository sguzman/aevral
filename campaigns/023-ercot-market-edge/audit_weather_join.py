#!/usr/bin/env python3
"""Offline coverage and timestamp audit; no fitting or scoring."""
import csv, math, sys, subprocess
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo
root=Path("results/C023")
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
tz=ZoneInfo("America/Chicago")
locations={"houston","dallas","austin","san_antonio","midland","abilene","corpus_christi","tyler"}
def rows(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))
def verify(p):
    subprocess.run(["sha256sum","-c","EVIDENCE.sha256"],cwd=p,check=True)
def write(name,header,data):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(data)
native=root/"native-load-corpus"
verify(native)
physical={}
for r in rows(native/"daily.csv"):
    d=date.fromisoformat(r["operating_date"])
    assert d not in physical
    assert r["label_provenance"]=="annual_native_load_revision_unknown"
    assert math.isfinite(float(r["peak_mw"])) and float(r["peak_mw"])>0
    physical[d]=r
start=date(2023,1,1); end=date(2026,1,1)
expected={start+timedelta(days=i) for i in range((end-start).days)}
weather={}; monthly=[]; source_total=0; late=0; missing_timestamp=0; exceptions=[]
for y in range(2023,2026):
    for m in range(1,13):
        p=root/f"weather-corpus-{y}-{m:02d}"
        verify(p)
        assert not rows(p/"issues.csv")
        ds={d for d in expected if d.year==y and d.month==m}
        keys={(d,h,l) for d in ds for h in (6,15,21) for l in locations}
        src={}
        for r in rows(p/"sources.csv"):
            d=datetime.strptime(r["init_date_utc"],"%Y%m%d").date()
            lead=int(r["lead_hours"])
            init=datetime.combine(d,datetime.min.time(),timezone.utc)
            valid=(init+timedelta(hours=lead)).astimezone(tz)
            assert d in ds and valid.date()==d and valid.hour in (6,15,21) and valid.minute==0
            k=(d,valid.hour); assert k not in src
            assert int(r["byte_end"])-int(r["byte_start"])+1==int(r["bytes"])
            assert len(r["sha256"])==64 and all(c in "0123456789abcdef" for c in r["sha256"])
            src[k]=r
            lm=r["last_modified"]
            if not lm:
                missing_timestamp+=1
                exceptions.append([d.isoformat(),lead,valid.hour,lm,"missing_timestamp"])
            else:
                published=parsedate_to_datetime(lm)
                cutoff=datetime.combine(d,datetime.min.time(),tz)
                if published>cutoff:
                    late+=1
                    exceptions.append([d.isoformat(),lead,valid.hour,lm,"modified_after_local_midnight"])
        assert set(src)=={(d,h) for d in ds for h in (6,15,21)}
        seen=set()
        for r in rows(p/"temperature.csv"):
            d=datetime.strptime(r["init_date_utc"],"%Y%m%d").date()
            valid=datetime.fromisoformat(r["valid_utc"])
            assert valid==datetime.combine(d,datetime.min.time(),timezone.utc)+timedelta(hours=int(r["lead_hours"]))
            local=valid.astimezone(tz)
            k=(d,local.hour,r["location"])
            assert local.date()==d and local.minute==0 and k in keys and k not in seen
            assert (d,local.hour) in src
            kelvin=float(r["kelvin"]); celsius=float(r["celsius"]); distance=float(r["distance_km"])
            assert math.isfinite(kelvin) and math.isfinite(celsius) and 200<kelvin<340
            assert abs(kelvin-273.15-celsius)<1e-8 and 0<=distance<=5
            seen.add(k); weather[k]=celsius
        assert seen==keys
        source_total+=len(src)
        monthly.append([f"{y}-{m:02d}",len(ds),len(src),len(seen),sum(d in physical for d in ds)])
assert len(weather)==26304 and source_total==3288
matched=sorted(expected & physical.keys())
missing=sorted(expected-physical.keys())
write("timestamp_exceptions.csv",["operating_date","lead_hours","local_hour","last_modified","reason"],exceptions)
write("monthly.csv",["month","weather_days","fields","observations","matched_physical_days"],monthly)
write("missing_physical.csv",["operating_date"],[[d.isoformat()] for d in missing])
feature_keys=[(h,l) for h in (6,15,21) for l in sorted(locations)]
write("joined.csv",["operating_date","peak_mw","label_provenance"]+[f"temp_c_{h:02d}_{l}" for h,l in feature_keys],[[d.isoformat(),physical[d]["peak_mw"],physical[d]["label_provenance"]]+[weather[d,h,l] for h,l in feature_keys] for d in matched])
write("summary.csv",["weather_days","fields","observations","matched_days","missing_physical_days","missing_modification_timestamp","modified_after_local_midnight"],[[len(expected),source_total,len(weather),len(matched),len(missing),missing_timestamp,late]])
print("Offline join:",len(matched),"matched days;",len(missing),"missing native days;",late,"objects modified after local midnight;",missing_timestamp,"missing modification timestamps. No scores.")
