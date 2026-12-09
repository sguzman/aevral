"""S01 one-pass bounded acquisition of official Philadelphia Fed CPI workbooks."""
import csv, datetime as dt, hashlib, io, json, pathlib, sys, time, urllib.error, urllib.parse, urllib.request, xml.etree.ElementTree as ET, zipfile

out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
raw=out/"raw";raw.mkdir()
spec=list(csv.DictReader(open("campaigns/027-inflation-vintages/s01-sources.csv")))
assert len(spec)==6 and len({r["id"] for r in spec})==6
host="www.philadelphiafed.org"
MAX_REQUESTS=8;MAX_BODY=16*1024*1024;MAX_TOTAL=48*1024*1024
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
receipts=[];results=[];used=0;total=0;blocked=False;last=None
for row in spec:
    ident,kind,url=row["id"],row["kind"],row["url"]
    result={"id":ident,"kind":kind,"source_url":url,"status":"not_attempted"}
    if blocked:
        result["status"]="skipped_host_blocked";results.append(result);continue
    while True:
        if used>=MAX_REQUESTS or total>=MAX_TOTAL:
            result["status"]="budget_stop";break
        p=urllib.parse.urlsplit(url)
        if p.scheme!="https" or p.hostname!=host or p.username or p.password:
            result["status"]="redirect_not_allowed";blocked=True;break
        if last is not None:time.sleep(max(0,2-(time.monotonic()-last)))
        last=time.monotonic();used+=1
        rec={"id":ident,"request":used,"url":url,"requested_utc":now()}
        data=bytearray()
        file=raw/f"{ident}-{used}.body"
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Aevral research public-data feasibility probe","Accept-Encoding":"identity"})
            try:resp=opener.open(req,timeout=60)
            except urllib.error.HTTPError as e:resp=e
            with resp:
                rec.update(http_status=resp.code,content_type=resp.headers.get("Content-Type",""),location=resp.headers.get("Location",""),response_date=resp.headers.get("Date",""))
                cap=min(MAX_BODY,MAX_TOTAL-total)
                while len(data)<cap:
                    chunk=resp.read(min(65536,cap-len(data)))
                    if not chunk:break
                    data.extend(chunk);total+=len(chunk)
                file.write_bytes(data)
                rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),file=str(file.relative_to(out)),retrieved_utc=now())
                if len(data)==cap:result["status"]="body_cap_reached";blocked=True
                elif resp.code in (301,302,303,307,308):
                    rec["outcome"]="redirect";receipts.append(rec);url=urllib.parse.urljoin(url,rec["location"]);continue
                elif resp.code!=200:result["status"]=f"http_{resp.code}";blocked=True
                else:
                    try:
                        result["inspection"]=inspect(bytes(data),kind);result["status"]="usable"
                    except Exception as e:
                        result.update(status="schema_unverified",error=f"{type(e).__name__}: {e}");blocked=True
        except (OSError,urllib.error.URLError,ValueError) as e:
            file.write_bytes(data)
            rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),file=str(file.relative_to(out)),retrieved_utc=now(),error=str(e))
            result.update(status="transport_failure",error=str(e));blocked=True
        rec["outcome"]=result["status"];receipts.append(rec);result["request"]=used;break
    results.append(result)
    print(ident,result["status"],flush=True)
    # Checkpoint after every source; preserve partial evidence on later failure.
    (out/"receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
    (out/"summary.json").write_text(json.dumps({"requests":used,"recorded_body_bytes":total,"sources":results},indent=2)+"\n")
assert used<=MAX_REQUESTS and total<=MAX_TOTAL and len(results)==6
print(f"PROBE_COMPLETE requests={used} recorded_bytes={total} usable={sum(x['status']=='usable' for x in results)}")
