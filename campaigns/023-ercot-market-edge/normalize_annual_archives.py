#!/usr/bin/env python3
"""Validate annual native-load archives separately; compare overlap, never merge labels."""
import csv,hashlib,io,math,re,sys,time,zipfile
from pathlib import Path
from datetime import date,datetime,timedelta,timezone
from collections import defaultdict,Counter
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
from openpyxl import load_workbook
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
tz=ZoneInfo("America/Chicago")
def read(p):
    with open(p,newline="") as f:return list(csv.DictReader(f))
def write(name,fields,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields);w.writerows(rows)
sources=[];daily=[];issues=[];hourly=[];coverage=[];overlap=[]
header=["Hour Ending","COAST","EAST","FWEST","NORTH","NCENT","SOUTH","SCENT","WEST","ERCOT"]
for src in read("results/C023/annual-archive-probe/sources.csv"):
    year=int(src["year"])
    with urlopen(Request(src["url"],headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=60) as r:
        data=r.read(30_000_001)
        assert len(data)<=30_000_000
        digest=hashlib.sha256(data).hexdigest()
        sources.append([year,src["url"],r.status,len(data),digest,int(digest==src["sha256"]),datetime.now(timezone.utc).isoformat()])
    assert digest==src["sha256"],f"archive changed {year}; refreeze before parsing"
    byday=defaultdict(list);unmapped=0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members=[m for m in z.namelist() if m.lower().endswith(".xlsx")]
        assert len(members)==1 and sum(x.file_size for x in z.infolist())<=150_000_000
        wb=load_workbook(io.BytesIO(z.read(members[0])),read_only=True,data_only=True)
        assert len(wb.worksheets)==1
        rows=iter(wb.worksheets[0].values)
        assert list(next(rows))==header
        for i,row in enumerate(rows,2):
            if all(x is None for x in row):continue
            raw=str(row[0]).strip()
            # Preserve operating date on HE24:00, not next day. DST labels
            # remain raw and ordinal; nonstandard encodings quarantined.
            m=re.fullmatch(r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}):00\s*(?:\*|DST|CST|CDT)?",raw,re.I)
            if not m:
                issues.append([year,"","unmapped_hour_label",f"row {i}: {raw}"]);unmapped+=1;continue
            d=datetime.strptime(m[1],"%m/%d/%Y").date();h=int(m[2])
            assert d.year==year,(year,raw)
            try:
                v=[float(x) for x in row[1:]]
                assert len(v)==9 and all(math.isfinite(x) and x>=0 for x in v)
                assert abs(sum(v[:8])-v[8])<=0.05
                assert 1<=h<=24
                byday[d].append((i,raw,h,v))
            except (ValueError,TypeError,AssertionError):
                byday[d].append((i,raw,h,None))
        wb.close()
    accepted=0
    for d,rr in sorted(byday.items()):
        a=datetime.combine(d,datetime.min.time(),tz).astimezone(timezone.utc)
        b=datetime.combine(d+timedelta(days=1),datetime.min.time(),tz).astimezone(timezone.utc)
        n=int((b-a).total_seconds()/3600)
        hs=[r[2] for r in rr]
        good=len(rr)==n and all(r[3] is not None for r in rr)
        if n==24:good=good and hs==list(range(1,25))
        elif n==23:good=good and hs==[1]+list(range(3,25))
        elif n==25:good=good and hs==[1,2,2]+list(range(3,25))
        if not good:
            issues.append([year,d.isoformat(),"quarantined_day",f"expected {n}; rows {len(rr)}; labels {hs}; invalid values {sum(r[3] is None for r in rr)}"])
            continue
        if n!=24:issues.append([year,d.isoformat(),"dst_daily_only",repr([r[1] for r in rr])])
        peak=max(r[3][-1] for r in rr)
        daily.append([d.isoformat(),n,format(peak,".6f"),"annual_native_load_revision_unknown"])
        for j,(_,raw,h,v) in enumerate(rr,1):
            hourly.append([d.isoformat(),j,raw,*[format(x,".6f") for x in v]])
        accepted+=1
    first=min(byday);last=max(byday)
    missing=[first+timedelta(days=i) for i in range((last-first).days+1) if first+timedelta(days=i) not in byday]
    for d in missing:issues.append([year,d.isoformat(),"missing_calendar_day","no mapped rows"])
    coverage.append([year,first.isoformat(),last.isoformat(),len(byday),accepted,len(missing),unmapped])
    time.sleep(1.1)
display={r["operating_date"]:r for r in read("results/C023/physical-daily-corpus/daily.csv")}
for d,n,p,_ in daily:
    if d in display:
        other=float(display[d]["peak_mw"]);delta=float(p)-other
        overlap.append([d,p,other,format(delta,".6f"),int(abs(delta)<=0.05)])
write("sources.csv",["year","url","status","bytes","sha256","matches_probe","retrieved_utc"],sources)
write("coverage.csv",["year","first_date","last_date","mapped_days","accepted_days","missing_calendar_days","unmapped_rows"],coverage)
write("daily.csv",["operating_date","hours","peak_mw","label_provenance"],daily)
write("hourly.csv",["operating_date","row_ordinal","hour_ending_raw",*[x.lower()+"_mw" for x in header[1:]]],hourly)
write("issues.csv",["year","date","kind","detail"],issues)
write("overlap.csv",["date","native_peak_mw","display_peak_mw","difference_mw","within_005_mw"],overlap)
print("Native-load physical corpus:",len(daily),"days",len(hourly),"hours;",len(overlap),"overlap days;",sum(r[-1] for r in overlap),"within 0.05 MW. No merge or settlement verification.")
assert all(r[4]>=300 for r in coverage if r[0]<2026),"insufficient full-year coverage"
assert len(overlap)>=30,"insufficient overlap for equivalence audit"
