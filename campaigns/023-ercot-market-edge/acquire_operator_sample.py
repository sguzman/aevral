#!/usr/bin/env python3
"""Bounded public operator vintage acquisition; filename timestamps unverified."""
import csv,hashlib,io,re,sys,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
from html.parser import HTMLParser
from urllib.request import Request,urlopen
from urllib.parse import urljoin,urlparse
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
BASE="https://www.ercot.com"
LIST=BASE+"/misapp/GetReports.do?reportTypeId=14837"
def fetch(url,cap):
    with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=45) as r:
        assert urlparse(r.url).hostname=="www.ercot.com",r.url
        b=r.read(cap+1);assert len(b)<=cap
        return b,r.status,r.headers.get("Last-Modified","")
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
class Listing(HTMLParser):
    def __init__(self):
        super().__init__();self.rows=[];self.row=None;self.links=None
    def handle_starttag(self,t,a):
        if t=="tr":self.row=[];self.links=[]
        if t=="a" and self.row is not None:
            self.links.append(dict(a).get("href",""))
    def handle_data(self,s):
        if self.row is not None:self.row.append(s)
    def handle_endtag(self,t):
        if t=="tr" and self.row is not None:
            self.rows.append((" ".join("".join(self.row).split()),self.links));self.row=None;self.links=None
body,status,lm=fetch(LIST,2_000_000)
(out/"listing.html").write_bytes(body)
p=Listing();p.feed(body.decode("iso-8859-1"))
records=[]
for row,links in p.rows:
    m=re.search(r"cdr\.00014837\.\d+\.(\d{8})\.(\d{9})\.LFMODWEATHERNP3565_csv\.zip",row)
    if not m:continue
    eligible=[u for u in links if re.fullmatch(r"/misdownload/servlets/mirDownload\?mimic_duns=000000000&doclookupId=\d+",u)]
    assert len(eligible)==1,(row,links)
    records.append([m[1],m[2],m[0],urljoin(BASE,eligible[0])])
assert records,"no CSV report links"
assert len({r[2] for r in records})==len(records)
write("inventory.csv",["filename_date","filename_time","filename","url"],sorted(records))
# Freeze a morning and prior-evening-style pair of filename clock slots.
# These are not yet confirmed local publication timestamps or causal cutoffs.
chosen=[r for r in sorted(records) if r[1][:4] in ("0830","1830") and "20261124"<=r[0]<="20261201"]
assert len(chosen)<=16
sources=[];schemas=[];issues=[]
for day,clock,name,url in chosen:
    try:
        b,status,lm=fetch(url,10_000_000)
        digest=hashlib.sha256(b).hexdigest()
        sources.append([day,clock,name,url,status,len(b),digest,lm,datetime.now(timezone.utc).isoformat()])
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            members=[x for x in z.infolist() if x.filename.lower().endswith(".csv") and not x.is_dir()]
            assert len(members)==1 and sum(x.file_size for x in z.infolist())<=30_000_000
            raw=z.read(members[0]);rows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            assert len(rows)>1
            # Fixed safe output filename, no extraction to attacker-controlled paths.
            (out/(day+"-"+clock+".csv")).write_bytes(raw)
            schemas.append([day,clock,members[0].filename,len(rows)-1,len(rows[0]),repr(rows[0]),repr(rows[1:4])])
    except Exception as e:
        issues.append([day,clock,type(e).__name__,str(e)]);break
    time.sleep(1.2)
write("sources.csv",["filename_date","filename_time","filename","url","status","bytes","sha256","last_modified","retrieved_utc"],sources)
write("schemas.csv",["filename_date","filename_time","member","data_rows","columns","header","sample"],schemas)
write("issues.csv",["filename_date","filename_time","kind","detail"],issues)
print("CSV listing",len(records),"selected",len(chosen),"validated ZIP members",len(schemas),"issues",len(issues))
assert chosen and len(schemas)==len(chosen),"sample acquisition incomplete"
