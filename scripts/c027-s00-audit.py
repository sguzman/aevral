"""Audit initial probe evidence offline and extract documented public links."""
import csv,hashlib,json,pathlib,sys,urllib.parse
from html.parser import HTMLParser
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
s=json.loads((p/"summary.json").read_text());r=json.loads((p/"receipts.json").read_text())
assert len(r)==s["requests"]==4
assert [x["request"] for x in r]==list(range(1,5))
assert sum(x.get("body_bytes",0) for x in r)==s["received_body_bytes"]==224044
assert [x["status"] for x in s["sources"]]==["transport_failure","http_403","skipped_host_blocked","skipped_host_blocked","usable","usable"]
for x in r:
    if "file" in x:
        b=(p/x["file"]).read_bytes()
        assert len(b)==x["body_bytes"] and hashlib.sha256(b).hexdigest()==x["sha256"]
class Links(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.href=None;self.label=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":self.href=dict(attrs).get("href");self.label=[]
    def handle_data(self,data):
        if self.href:self.label.append(data)
    def handle_endtag(self,tag):
        if tag=="a" and self.href:
            self.links.append((self.href," ".join(" ".join(self.label).split())));self.href=None
rows=[]
for x in r:
    if x["outcome"]!="usable":continue
    parser=Links();parser.feed((p/x["file"]).read_text(errors="replace"))
    for href,label in parser.links:
        url=urllib.parse.urljoin(x["url"],href)
        if urllib.parse.urlsplit(url).scheme!="https":continue
        if any(w in (url+" "+label).lower() for w in (".xls",".csv",".zip",".pdf","vintage","nowcast","data file","first-release")):
            rows.append((x["id"],label,url))
with (out/"documented-links.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["source","label","url"]);w.writerows(sorted(set(rows)))
print("PASS 4 requests, 224044 recorded body bytes, 3 raw bodies, 2 accessible HTML pages; no CPI labels verified")
