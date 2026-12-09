"""C027 S00: bounded public-source probe. No automatic retries, no credentials."""
import csv,datetime as dt,hashlib,io,json,math,pathlib,re,sys,time,urllib.error,urllib.parse,urllib.request
from html.parser import HTMLParser

MANIFEST=pathlib.Path("campaigns/027-inflation-vintages/s00-sources.csv")
OUT=pathlib.Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
RAW=OUT/"raw";RAW.mkdir()
MAX_REQUESTS=8;MAX_BODY=4*1024*1024;MAX_TOTAL=24*1024*1024
used=0;received=0;last=None;blocked=set()
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
class Text(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.parts=[]
    def handle_data(self,s):self.parts.append(s)
def inspect(kind,body):
    if kind=="html":
        p=Text();p.feed(body.decode("utf-8",errors="replace"))
        t=" ".join(" ".join(p.parts).split())
        return {"text_chars":len(t),"excerpt":t[:240],"has_cpi":bool(re.search(r"consumer price index|\bCPI\b",t,re.I)),"has_nowcast":bool(re.search(r"nowcast",t,re.I))}
    data=list(csv.reader(io.StringIO(body.decode("utf-8-sig"))))
    assert len(data)>2 and data[0][0].strip().lower()=="sasdate" and len(data[0])>10
    assert data[1][0].strip().lower()=="transform:"
    assert len(set(data[0]))==len(data[0])
    assert all(len(r)==len(data[0]) for r in data[1:])
    for code in data[1][1:]:assert float(code).is_integer() and 1<=float(code)<=7
    dates=[dt.datetime.strptime(r[0].strip(),"%m/%d/%Y").date().isoformat() for r in data[2:]]
    assert dates==sorted(set(dates))
    return {"series":len(data[0])-1,"rows":len(dates),"first":dates[0],"last":dates[-1],"cpi_columns":[c for c in data[0] if "CPI" in c.upper()],"transform_codes":sorted(set(data[1][1:]))}
with MANIFEST.open(newline="") as f: specs=list(csv.DictReader(f))
assert len(specs)==6
hosts={urllib.parse.urlsplit(s["url"]).hostname for s in specs}
receipts=[];summary=[]
for s in specs:
    ident=s["id"];url=s["url"];host=urllib.parse.urlsplit(url).hostname
    result={"id":ident,"kind":s["kind"],"source_url":url,"status":"not_attempted"}
    if host in blocked:
        result["status"]="skipped_host_blocked";summary.append(result);continue
    while True:
        if used>=MAX_REQUESTS or received>=MAX_TOTAL:
            result["status"]="budget_stop";break
        parsed=urllib.parse.urlsplit(url)
        if parsed.scheme!="https" or parsed.hostname not in hosts or parsed.username or parsed.password:
            result["status"]="redirect_not_allowed";blocked.add(host);break
        if last is not None:time.sleep(max(0,2-(time.monotonic()-last)))
        used+=1;last=time.monotonic()
        rec={"id":ident,"request":used,"url":url,"requested_utc":now()}
        path=RAW/f"{ident}-{used}.body"
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Aevral research public-data feasibility probe","Accept-Encoding":"identity"})
            try:resp=opener.open(req,timeout=60)
            except urllib.error.HTTPError as e:resp=e
            with resp:
                status=resp.code;rec.update(http_status=status,content_type=resp.headers.get("Content-Type",""),response_date=resp.headers.get("Date",""),location=resp.headers.get("Location",""))
                cap=min(MAX_BODY,MAX_TOTAL-received)
                data=bytearray()
                # Never read beyond the remaining per-response/total cap.
                while len(data)<cap:
                    chunk=resp.read(min(65536,cap-len(data)))
                    if not chunk:break
                    data.extend(chunk);received+=len(chunk)
                rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),file=str(path.relative_to(OUT)),retrieved_utc=now())
                path.write_bytes(data)
                if len(data)==cap:
                    result["status"]="body_cap_reached";blocked.add(host)
                elif status in (301,302,303,307,308):
                    rec["outcome"]="redirect";receipts.append(rec)
                    url=urllib.parse.urljoin(url,rec["location"]);continue
                elif status!=200:
                    result["status"]=f"http_{status}";blocked.add(host)
                else:
                    try:
                        if s["kind"]=="csv":
                            assert not bytes(data[:512]).lstrip().lower().startswith((b"<html",b"<!doctype"))
                        result["inspection"]=inspect(s["kind"],bytes(data))
                        if s["kind"]=="html":
                            assert "html" in rec["content_type"].lower()
                            assert result["inspection"]["has_cpi"] or result["inspection"]["has_nowcast"]
                        result["status"]="usable"
                    except Exception as e:
                        result.update(status="schema_unverified",error=f"{type(e).__name__}: {e}")
                        blocked.add(host)
                rec["outcome"]=result["status"];result["request"]=used;receipts.append(rec);break
        except (OSError,urllib.error.URLError,ValueError) as e:
            rec.update(outcome="transport_failure",error=str(e),retrieved_utc=now());receipts.append(rec)
            result.update(status="transport_failure",error=str(e));blocked.add(host);break
    summary.append(result)
    print(ident,result["status"],flush=True)
assert used<=MAX_REQUESTS and received<=MAX_TOTAL
(OUT/"receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
(OUT/"summary.json").write_text(json.dumps({"requests":used,"received_body_bytes":received,"sources":summary},indent=2)+"\n")
print(f"PROBE_COMPLETE requests={used} body_bytes={received} usable={sum(r['status']=='usable' for r in summary)}")
