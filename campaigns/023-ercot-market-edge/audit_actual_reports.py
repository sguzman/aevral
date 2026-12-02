#!/usr/bin/env python3
"""Validate archived actual report candidates and compare separate physical labels."""
import csv,hashlib,sys,statistics
from pathlib import Path
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from zoneinfo import ZoneInfo
root=Path("results/C023");src=root/"actual-report-capture"
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
display={r["operating_date"]:Decimal(r["peak_mw"]) for r in read(root/"physical-daily-corpus/daily.csv")}
native={r["operating_date"]:Decimal(r["peak_mw"]) for r in read(root/"native-load-corpus/daily.csv")}
schemas={(r["filename_date"],r["filename_time"]):r for r in read(src/"schemas.csv")}
daily=[];hourly=[];pairs=[];issues=[]
tz=ZoneInfo("America/Chicago")
for s in read(src/"sources.csv"):
    day=s["filename_date"];clock=s["filename_time"]
    target=datetime.strptime(day,"%Y%m%d").date()-timedelta(days=1)
    date=target.isoformat()
    path=src/(day+"-"+clock+".csv")
    try:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==schemas[day,clock]["member_sha256"]
        rows=read(path)
        start=datetime.combine(target,datetime.min.time(),tz).astimezone(timezone.utc)
        end=datetime.combine(target+timedelta(days=1),datetime.min.time(),tz).astimezone(timezone.utc)
        n=int((end-start).total_seconds()/3600)
        assert len(rows)==n
        assert list(rows[0])==["OperDay","HourEnding","NORTH","SOUTH","WEST","HOUSTON","TOTAL","DSTFlag"]
        expected=[(h,"N") for h in range(1,25)]
        if n==25:expected.insert(2,(2,"Y"))
        assert n in (24,25)
        valid=[]
        for i,(r,(h,flag)) in enumerate(zip(rows,expected),1):
            assert datetime.strptime(r["OperDay"],"%m/%d/%Y").date()==target
            assert r["HourEnding"]==f"{h:02d}:00" and r["DSTFlag"]==flag
            v=[Decimal(r[k]) for k in ("NORTH","SOUTH","WEST","HOUSTON","TOTAL")]
            assert all(x.is_finite() and x>=0 for x in v)
            assert abs(sum(v[:4])-v[4])<=Decimal("0.03")
            valid.append([date,i,r["HourEnding"],flag,*v])
        peak=max(r[-1] for r in valid)
        daily.append([date,n,peak,day,clock,"listed_csv_first_release_unverified"])
        hourly.extend(valid)
        for name,reference in (("historical_display",display),("annual_native_load",native)):
            if date in reference:
                delta=peak-reference[date]
                pairs.append([date,name,peak,reference[date],delta,int(delta==0)])
    except (AssertionError,ValueError,KeyError,ArithmeticError) as e:
        issues.append([day,clock,date,type(e).__name__,str(e)])
write("daily.csv",["operating_date","hours","peak_mw","filename_date","filename_time","provenance"],daily)
write("hourly.csv",["operating_date","row_ordinal","hour_ending_raw","dst_flag","north_mw","south_mw","west_mw","houston_mw","total_mw"],hourly)
write("overlap.csv",["operating_date","reference","csv_peak_mw","reference_peak_mw","difference_mw","exact_match"],pairs)
write("issues.csv",["filename_date","filename_time","operating_date","kind","detail"],issues)
summary=[]
for name in sorted({r[1] for r in pairs}):
    rr=[r for r in pairs if r[1]==name];delta=[r[4] for r in rr]
    summary.append([name,len(rr),sum(r[-1] for r in rr),statistics.mean(map(abs,delta)),statistics.mean(delta),max(map(abs,delta))])
write("summary.csv",["reference","n","exact_matches","mae_mw","bias_mw","max_abs_mw"],summary)
print("Actual-report candidates:",len(daily),"days",len(hourly),"hours",len(issues),"issues;",len(pairs),"peak comparisons. First-release identity unverified.")
assert len(daily)==32 and len(hourly)==769 and not issues
assert len({r[0] for r in daily})==32
assert sum(r[1]=="historical_display" for r in pairs)==32
