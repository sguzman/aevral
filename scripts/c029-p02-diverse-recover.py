"""Bounded one-pass official RTDSM macro vintage panel acquisition."""
import csv,datetime as dt,hashlib,io,json,pathlib,re,sys,time,urllib.error,urllib.parse,urllib.request,xml.etree.ElementTree as ET,zipfile
from html.parser import HTMLParser
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
raw=out/"raw";raw.mkdir()
spec=list(csv.DictReader(open("campaigns/029-inflation-macro-panel/p02-diverse-candidates.csv")))
assert len(spec)==32
host="www.philadelphiafed.org";MAX_REQUESTS=28;MAX_BODY=12*1024*1024;MAX_TOTAL=64*1024*1024-3923242
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def inspect(body,kind):
    if kind=="pdf":
        assert body.startswith(b"%PDF-")
        return {"format":"pdf"}
    assert kind=="xlsx" and body.startswith(b"PK")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        names=z.namelist()
        assert len(names)==len(set(names)) and len(names)<1000
        assert sum(x.file_size for x in z.infolist())<=128*1024*1024
        assert z.testzip() is None
        ns={"m":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        wb=ET.fromstring(z.read("xl/workbook.xml"))
        sheets=[{"name":s.attrib["name"],"id":s.attrib["sheetId"]} for s in wb.findall("m:sheets/m:sheet",ns)]
        assert sheets
        dimensions={}
        for name in names:
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                root=ET.fromstring(z.read(name))
                d=root.find("m:dimension",ns)
                dimensions[name]={"dimension":d.attrib.get("ref") if d is not None else None,"rows":len(root.findall("m:sheetData/m:row",ns))}
        assert dimensions
        return {"format":"xlsx","sheets":sheets,"dimensions":dimensions}

class Links(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.href=None;self.label=[];self.links=[];self.text=[]
    def handle_starttag(self,tag,attrs):
        if tag=="a":self.href=dict(attrs).get("href");self.label=[]
    def handle_data(self,s):
        self.text.append(s)
        if self.href:self.label.append(s)
    def handle_endtag(self,tag):
        if tag=="a" and self.href:self.links.append((self.href," ".join(" ".join(self.label).split())));self.href=None
receipts=[];results=[];used=0;total=0;blocked=False;last=None
def save():
    (out/"receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
    (out/"summary.json").write_text(json.dumps({"requests":used,"recorded_body_bytes":total,"series":results},indent=2)+"\n")
def get(ident,url,kind):
    global used,total,blocked,last
    while True:
        if blocked:return None,"skipped_host_blocked"
        if used>=MAX_REQUESTS or total>=MAX_TOTAL:return None,"budget_stop"
        p=urllib.parse.urlsplit(url)
        if p.scheme!="https" or p.hostname!=host or p.username or p.password:
            blocked=True;return None,"redirect_not_allowed"
        if last is not None:time.sleep(max(0,2-(time.monotonic()-last)))
        last=time.monotonic();used+=1
        rec={"id":ident,"kind":kind,"request":used,"url":url,"requested_utc":now()}
        data=bytearray();file=raw/f"{ident}-{used}.body"
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Aevral research public-data feasibility probe","Accept-Encoding":"identity"})
            try:resp=opener.open(req,timeout=35)
            except urllib.error.HTTPError as e:resp=e
            with resp:
                rec.update(http_status=resp.code,content_type=resp.headers.get("Content-Type",""),location=resp.headers.get("Location",""),response_date=resp.headers.get("Date",""))
                cap=min(MAX_BODY,MAX_TOTAL-total)
                while len(data)<cap:
                    chunk=resp.read(min(65536,cap-len(data)))
                    if not chunk:break
                    data.extend(chunk);total+=len(chunk)
                if len(data)==cap:status="body_cap_reached";blocked=True
                elif resp.code in (301,302,303,307,308):status="redirect"
                elif resp.code!=200:status=f"http_{resp.code}";blocked=True
                else:status="received"
        except (OSError,urllib.error.URLError,ValueError) as e:
            status="transport_failure";blocked=True;rec["error"]=str(e)
        file.write_bytes(data)
        rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),file=str(file.relative_to(out)),retrieved_utc=now(),outcome=status)
        receipts.append(rec);save()
        if status=="redirect":
            url=urllib.parse.urljoin(url,rec["location"]);continue
        return (bytes(data),rec) if status=="received" else (None,status)
archived=pathlib.Path(sys.argv[2])
previous=json.loads((archived/"summary.json").read_text())
prior_receipts=json.loads((archived/"receipts.json").read_text())
assert previous["requests"]==40 and previous["recorded_body_bytes"]==3923242
pending=[x for x in previous["series"] if x["status"]=="ambiguous_or_missing_vintage_link"]
assert len(pending)==24
for row in pending:
    ident=row["series"];result={"series":ident,"group":row["group"],"page":row["page"],"page_context":row["page_context"]}
    r=next(r for r in prior_receipts if r["id"]==ident+"_page")
    body=(archived/r["file"]).read_bytes()
    assert len(body)==r["body_bytes"] and hashlib.sha256(body).hexdigest()==r["sha256"]
    p=Links();p.feed(body.decode("utf-8",errors="replace"))
    links=sorted(set(urllib.parse.urljoin(r["url"],href) for href,label in p.links if label=="All Quarterly Vintages" and urllib.parse.urlsplit(href).path.lower().endswith(".xlsx")))
    result["candidate_links"]=links
    if len(links)!=1:
        result["status"]="ambiguous_or_missing_vintage_link"
    else:
        url=links[0];result.update(selected_label="All Quarterly Vintages",selected_url=url,archived_page_sha256=r["sha256"])
        b,rec=get(ident+"_workbook",url,"xlsx")
        if b is None:result["status"]=rec
        else:
            try:result["inspection"]=inspect(b,"xlsx");result["status"]="usable"
            except Exception as e:result.update(status="schema_unverified",error=f"{type(e).__name__}: {e}");blocked=True
    results.append(result);save();print(ident,result["status"],flush=True)
assert used<=MAX_REQUESTS and total<=MAX_TOTAL and len(results)==24
print(f"RECOVERY_COMPLETE requests={used} recorded_bytes={total} usable={sum(x['status']=='usable' for x in results)}")
