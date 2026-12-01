#!/usr/bin/env python3
"""Small public ERCOT website probe; no API authentication or market data."""
import csv, hashlib, time, sys
from pathlib import Path
from html.parser import HTMLParser
from urllib.request import urlopen,Request
from urllib.error import HTTPError,URLError
from urllib.parse import urljoin
from datetime import datetime,timezone
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
class Parse(HTMLParser):
    def __init__(self):
        super().__init__();self.rows=[];self.row=None;self.cell=None;self.links=[]
    def handle_starttag(self,t,a):
        if t=="tr":self.row=[]
        if t in ("td","th") and self.row is not None:self.cell=[]
        if t=="a":
            href=dict(a).get("href","")
            if href:self.links.append(href)
    def handle_data(self,d):
        if self.cell is not None:self.cell.append(d)
    def handle_endtag(self,t):
        if t in ("td","th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()));self.cell=None
        if t=="tr" and self.row is not None:self.rows.append(self.row);self.row=None
def write(name,fields,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields);w.writerows(rows)
sources=[];tables=[];links=[]
dates=("20260828","20260930","20261031","20261101","20261102","20261115","20261129","20261130")
urls=[(d,f"https://www.ercot.com/content/cdr/html/{d}_actual_loads_of_forecast_zones.html") for d in dates]+[("archive","https://www.ercot.com/gridinfo/load/load_hist")]
for date,url in urls:
    try:
        with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=25) as r:
            status=r.status;body=r.read(2_000_001);hdr=r.headers
    except HTTPError as e:status=e.code;body=e.read(100000);hdr=e.headers
    except (URLError,TimeoutError) as e:status=0;body=str(e).encode();hdr={}
    assert len(body)<=2_000_000
    sources.append([date,url,status,len(body),hashlib.sha256(body).hexdigest(),hdr.get("Last-Modified",""),hdr.get("Content-Type",""),datetime.now(timezone.utc).isoformat()])
    if status==200:
        p=Parse();p.feed(body.decode("utf-8",errors="replace"))
        for i,row in enumerate(p.rows):
            if i<5 or date!="archive" and i==len(p.rows)-1:tables.append([date,i,len(row)," | ".join(row) if i<3 else ""])
        if date=="archive":
            for link in p.links:
                if any(x in link.lower() for x in (".xlsx",".xls",".zip",".csv")):links.append([urljoin(url,link)])
    if status in (403,429):break
    time.sleep(1)
write("sources.csv",["date","url","status","bytes","sha256","last_modified","content_type","retrieved_utc"],sources)
write("table-probes.csv",["date","row","width","header_or_sample"],tables)
write("archive-links.csv",["url"],links)
print("Public ERCOT discovery:",len(sources),"requests;",sum(r[2]==200 for r in sources),"HTTP200;",len(links),"archive links. No first-release or settlement verification.")
