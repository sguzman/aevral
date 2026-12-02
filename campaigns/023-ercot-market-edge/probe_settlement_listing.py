#!/usr/bin/env python3
"""Inventory public ERCOT actual-load report listings; no market API."""
import csv,hashlib,re,sys
from pathlib import Path
from datetime import datetime,timezone
from html.parser import HTMLParser
from urllib.request import Request,urlopen
from urllib.parse import urljoin,urlparse
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
url="https://www.ercot.com/misapp/GetReports.do?reportTypeId=14836"
class Listing(HTMLParser):
    def __init__(self):super().__init__();self.rows=[];self.row=None;self.links=[]
    def handle_starttag(self,t,a):
        if t=="tr":self.row=[];self.links=[]
        if t=="a" and self.row is not None:self.links.append(dict(a).get("href",""))
    def handle_data(self,s):
        if self.row is not None:self.row.append(s)
    def handle_endtag(self,t):
        if t=="tr" and self.row is not None:
            self.rows.append((" ".join("".join(self.row).split()),self.links));self.row=None
with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=45) as r:
    assert urlparse(r.url).hostname=="www.ercot.com"
    body=r.read(2_000_001);assert len(body)<=2_000_000
    metadata=[url,r.status,len(body),hashlib.sha256(body).hexdigest(),r.headers.get("Last-Modified",""),datetime.now(timezone.utc).isoformat()]
(out/"listing.html").write_bytes(body)
p=Listing();p.feed(body.decode("iso-8859-1"))
records=[]
for row,links in p.rows:
    for link in links:
        if re.fullmatch(r"/misdownload/servlets/mirDownload\?mimic_duns=000000000&doclookupId=\d+",link):
            m=re.search(r"cdr\.00014836\.\d+\.(\d{8})\.(\d{9})\.[^\s]+",row)
            records.append([m[1] if m else "",m[2] if m else "",m[0] if m else "",row,urljoin(url,link)])
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("source.csv",["url","status","bytes","sha256","last_modified","retrieved_utc"],[metadata])
write("inventory.csv",["filename_date","filename_time","filename","row_text","download_url"],records)
print("Actual-load listing:",len(records),"links;",sum(bool(r[0]) for r in records),"recognized filenames; no first-release claims.")
assert records,"no linked reports"
