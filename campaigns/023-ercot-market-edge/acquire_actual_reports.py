#!/usr/bin/env python3
"""Capture linked public ERCOT actual-load CSVs; do not assert first release."""
import csv,hashlib,io,re,sys,time,zipfile
from pathlib import Path
from datetime import datetime,timezone
from urllib.request import Request,urlopen
from urllib.parse import urlparse
src=Path("results/C023/actual-report-listing")
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
with (src/"inventory.csv").open(newline="") as f: records=list(csv.DictReader(f))
chosen=[r for r in records if r["filename"].endswith(".ACTUALSYSLOADFZNP6346_csv.zip")]
assert len(chosen)==32
assert len({r["filename_date"] for r in chosen})==32
sources=[];schemas=[];issues=[]
# Oldest first because the public listing rotates. Stop on any error.
for r in sorted(chosen,key=lambda r:r["filename_date"]):
    day=r["filename_date"];clock=r["filename_time"];url=r["download_url"]
    try:
        assert re.fullmatch(r"https://www\.ercot\.com/misdownload/servlets/mirDownload\?mimic_duns=000000000&doclookupId=\d+",url)
        with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=45) as response:
            assert urlparse(response.url).hostname=="www.ercot.com"
            b=response.read(2_000_001);assert len(b)<=2_000_000
            sources.append([day,clock,r["filename"],url,response.status,len(b),hashlib.sha256(b).hexdigest(),response.headers.get("Last-Modified",""),datetime.now(timezone.utc).isoformat()])
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            members=[x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith(".csv")]
            assert len(members)==1 and sum(x.file_size for x in z.infolist())<=5_000_000
            raw=z.read(members[0]);rows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            assert len(rows)>1
            (out/(day+"-"+clock+".csv")).write_bytes(raw)
            schemas.append([day,clock,members[0].filename,len(rows)-1,len(rows[0]),repr(rows[0]),repr(rows[1:4]),hashlib.sha256(raw).hexdigest()])
    except Exception as e:
        issues.append([day,clock,type(e).__name__,str(e)]);break
    time.sleep(1.2)
write("sources.csv",["filename_date","filename_time","filename","url","status","bytes","sha256","last_modified","retrieved_utc"],sources)
write("schemas.csv",["filename_date","filename_time","member","data_rows","columns","header","sample","member_sha256"],schemas)
write("issues.csv",["filename_date","filename_time","kind","detail"],issues)
print("Actual-load capture:",len(chosen),"requested candidates;",len(schemas),"validated ZIP members;",len(issues),"issues. First-release status unverified.")
assert len(schemas)==len(chosen),"capture incomplete"
