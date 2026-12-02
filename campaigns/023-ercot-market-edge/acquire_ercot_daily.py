#!/usr/bin/env python3
"""Bounded physical-only historical load corpus. Not first-release settlement."""
import csv, hashlib, time, sys
from pathlib import Path
from html.parser import HTMLParser
from urllib.request import Request,urlopen
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal
from zoneinfo import ZoneInfo
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
tz=ZoneInfo("America/Chicago")
class Table(HTMLParser):
    def __init__(self):
        super().__init__();self.rows=[];self.row=None;self.cell=None
    def handle_starttag(self,t,a):
        if t=="tr":self.row=[]
        if t in ("td","th") and self.row is not None:self.cell=[]
    def handle_data(self,s):
        if self.cell is not None:self.cell.append(s)
    def handle_endtag(self,t):
        if t in ("td","th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()));self.cell=None
        if t=="tr" and self.row is not None:self.rows.append(self.row);self.row=None
def write(name,fields,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields);w.writerows(rows)
sources=[];hourly=[];daily=[];issues=[]
start=date(2026,8,28);end=date(2026,11,30)
for i in range((end-start).days+1):
    d=start+timedelta(days=i)
    url=f"https://www.ercot.com/content/cdr/html/{d:%Y%m%d}_actual_loads_of_forecast_zones.html"
    try:
        with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=25) as r:
            body=r.read(2_000_001);assert len(body)<=2_000_000
            modified=r.headers.get("Last-Modified","")
            sources.append([d.isoformat(),url,r.status,len(body),hashlib.sha256(body).hexdigest(),modified,datetime.now(timezone.utc).isoformat()])
    except Exception as e:
        issues.append([d.isoformat(),"request_failed",str(e)]);print("Request failed",d,repr(e),flush=True);break
    p=Table();p.feed(body.decode("utf-8",errors="strict"))
    expected=["Oper Day","Hour Ending","NORTH","SOUTH","WEST","HOUSTON","TOTAL"]
    try:
        assert p.rows[0]==expected,repr(p.rows[:1])
        a=datetime.combine(d,datetime.min.time(),tz).astimezone(timezone.utc)
        b=datetime.combine(d+timedelta(days=1),datetime.min.time(),tz).astimezone(timezone.utc)
        n=int((b-a).total_seconds()//3600)
        if len(p.rows)!=n+1:
            issues.append([d.isoformat(),"incomplete_day",f"expected {n}, observed {len(p.rows)-1}"])
            print("Quarantined incomplete day",d,n,len(p.rows)-1,flush=True)
            time.sleep(1.1)
            continue
        vals=[]
        for j,row in enumerate(p.rows[1:]):
            assert len(row)==7 and row[0]==d.strftime("%m/%d/%Y"),repr(row)
            # Store the original hour-ending label and ordered position. Do not
            # infer an hourly UTC mapping for a repeated DST label.
            v=[Decimal(x.replace(",","")) for x in row[2:]]
            assert all(x.is_finite() and x>=0 for x in v)
            assert abs(sum(v[:4])-v[4])<=Decimal("0.03"),repr(row)
            vals.append([d.isoformat(),j+1,row[1],*[str(x) for x in v]])
        if n==24:
            assert [r[2] for r in vals]==[f"{h:02d}00" for h in range(1,25)]
        else:
            # Explicit quarantine of DST mapping; daily max is order-independent.
            issues.append([d.isoformat(),"dst_hour_mapping_unverified",repr([r[2] for r in vals])])
        hourly.extend(vals)
        peak=max(Decimal(r[-1]) for r in vals)
        daily.append([d.isoformat(),n,str(peak),"historical_display_revision_unknown"])
    except (AssertionError,ValueError,ArithmeticError,IndexError) as e:
        issues.append([d.isoformat(),"schema_or_value_failure",str(e)]);print("Validation failed",d,repr(e),flush=True);break
    time.sleep(1.1)
write("sources.csv",["date","url","http_status","bytes","sha256","last_modified","retrieved_utc"],sources)
write("hourly.csv",["operating_date","row_ordinal","hour_ending_raw","north_mw","south_mw","west_mw","houston_mw","total_mw"],hourly)
write("daily.csv",["operating_date","hours","peak_mw","label_provenance"],daily)
write("issues.csv",["date","kind","detail"],issues)
print("Physical-only daily coverage",len(daily),"/",(end-start).days+1,"hourly rows",len(hourly),"issues",len(issues))
assert len(sources)==(end-start).days+1,"acquisition terminated early; inspect diagnostics"
assert len(daily)>=85,"insufficient validated days"
assert all(r[1] in ("incomplete_day","dst_hour_mapping_unverified") for r in issues),"unexpected validation issue"
