#!/usr/bin/env python3
"""Public report metadata probe; no authenticated API or market requests."""
import csv,hashlib,json,sys,time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from datetime import datetime,timezone
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
urls=[
("product","https://www.ercot.com/mp/data-products/data-product-details?id=NP3-565-CD"),
("listing","https://www.ercot.com/misapp/GetReports.do?reportTypeId=14837"),
("previous_day_display","https://www.ercot.com/content/cdr/html/loadForecastVsActualPreviousDay.html")]
rows=[]
for name,url in urls:
    try:
        with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0"}),timeout=30) as r:
            body=r.read(15_000_001);status=r.status;ctype=r.headers.get("Content-Type","")
    except HTTPError as e:body=e.read(100000);status=e.code;ctype=e.headers.get("Content-Type","")
    except (URLError,TimeoutError) as e:body=str(e).encode();status=0;ctype=""
    assert len(body)<=15_000_000
    rows.append([name,url,status,len(body),hashlib.sha256(body).hexdigest(),ctype,datetime.now(timezone.utc).isoformat()])
    if status==200:
        if name=="listing":
            try:
                data=json.loads(body)
                records=data["ListDocsByRptTypeRes"]["DocumentList"]
                docs=[r["Document"] for r in records]
                keys=sorted(set(k for d in docs for k in d))
                result={"count":len(docs),"keys":keys,"samples":docs[:3],"publish_min":min((str(d.get("PublishDate","")) for d in docs),default=""),"publish_max":max((str(d.get("PublishDate","")) for d in docs),default="")}
            except (ValueError,KeyError,TypeError) as e:
                result={"schema_unverified":str(e),"sample":body[:500].decode(errors="replace")}
            from html.parser import HTMLParser
            class Listing(HTMLParser):
                def __init__(self):
                    super().__init__();self.links=[];self.rows=[];self.row=None;self.cell=None
                def handle_starttag(self,t,a):
                    a=dict(a)
                    if t=="a":self.links.append({k:v for k,v in a.items() if k in ("href","onclick","title")})
                    if t=="tr":self.row=[]
                    if t in ("td","th") and self.row is not None:self.cell=[]
                def handle_data(self,s):
                    if self.cell is not None:self.cell.append(s)
                def handle_endtag(self,t):
                    if t in ("td","th") and self.cell is not None:
                        self.row.append(" ".join("".join(self.cell).split()));self.cell=None
                    if t=="tr" and self.row is not None:self.rows.append(self.row);self.row=None
            if "html" in ctype.lower():
                parser=Listing();parser.feed(body.decode("iso-8859-1"))
                result={"format":"html","row_count":len(parser.rows),"first_rows":parser.rows[:8],"last_rows":parser.rows[-8:],"link_count":len(parser.links),"sample_links":parser.links[:20]}
            (out/"listing.json").write_text(json.dumps(result,indent=2)+"\n")
        else:
            from html.parser import HTMLParser
            class P(HTMLParser):
                def __init__(self):super().__init__();self.links=[]
                def handle_starttag(self,t,a):
                    if t=="a" and dict(a).get("href"):self.links.append(dict(a)["href"])
            p=P();p.feed(body.decode(errors="replace"))
            (out/(name+"-links.json")).write_text(json.dumps(p.links,indent=2)+"\n")
    if status in (403,429):break
    time.sleep(1.1)
with (out/"sources.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["name","url","status","bytes","sha256","content_type","retrieved_utc"]);w.writerows(rows)
print("Operator metadata:",len(rows),"requests;",sum(r[2]==200 for r in rows),"HTTP200. No forecast vintage or scores verified.")
