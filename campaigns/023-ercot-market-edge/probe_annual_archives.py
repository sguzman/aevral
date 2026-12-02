#!/usr/bin/env python3
"""Inspect permitted ERCOT annual archive schemas; no training or market access."""
import csv, hashlib, io, sys, time, zipfile
from pathlib import Path
from urllib.request import Request,urlopen
from datetime import datetime,timezone
from openpyxl import load_workbook
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
links=list(csv.DictReader(open("results/C023/ercot-physical-source/archive-links.csv")))
sources=[];sheets=[]
for year in (2023,2024,2025,2026):
    urls=[r["url"] for r in links if r["url"].endswith(f"Native_Load_{year}.zip")]
    assert len(urls)==1,year
    url=urls[0]
    with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=60) as r:
        data=r.read(30_000_001)
        assert len(data)<=30_000_000
        sources.append([year,url,r.status,len(data),hashlib.sha256(data).hexdigest(),r.headers.get("Last-Modified",""),datetime.now(timezone.utc).isoformat()])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert sum(x.file_size for x in z.infolist())<=150_000_000
        for member in z.namelist():
            if not member.lower().endswith(".xlsx"):
                sheets.append([year,member,"","","","unsupported member; inspect"])
                continue
            with z.open(member) as f:
                wb=load_workbook(io.BytesIO(f.read()),read_only=True,data_only=True)
            for ws in wb:
                sample=list(ws.iter_rows(min_row=1,max_row=4,values_only=True))
                sheets.append([year,member,ws.title,ws.max_row,ws.max_column,repr(sample)])
            wb.close()
    time.sleep(1.1)
for name,fields,rows in [
    ("sources.csv",["year","url","status","bytes","sha256","last_modified","retrieved_utc"],sources),
    ("sheets.csv",["year","member","sheet","rows","columns","sample"],sheets)]:
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields);w.writerows(rows)
print("Annual archive schema discovery",len(sources),"archives",len(sheets),"sheet/member records. No forecasts or settlement claims.")
