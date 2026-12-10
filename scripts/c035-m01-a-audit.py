"""Independent XML/Decimal PPI replay and bounded ADS/CFNAI schema inspection."""
import csv,datetime as dt,hashlib,io,json,math,pathlib,posixpath,re,sys,tempfile,time,urllib.error,urllib.request,urllib.parse,zipfile,xml.etree.ElementTree as E
from decimal import Decimal
N="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R="{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
P="{http://schemas.openxmlformats.org/package/2006/relationships}"
def colnum(ref):
    letters=re.fullmatch(r"([A-Z]+)[0-9]+",ref).group(1);n=0
    for c in letters:n=n*26+ord(c)-64
    return n
def read_book(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        strings=[]
        if "xl/sharedStrings.xml" in z.namelist():
            for si in E.fromstring(z.read("xl/sharedStrings.xml")):
                strings.append("".join(t.text or "" for t in si.iter(N+"t")))
        rel={r.attrib["Id"]:r.attrib["Target"] for r in E.fromstring(z.read("xl/_rels/workbook.xml.rels")).findall(P+"Relationship")}
        wb=E.fromstring(z.read("xl/workbook.xml"))
        for sheet in wb.find(N+"sheets"):
            target=rel[sheet.attrib[R+"id"]]
            dest=target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl",target))
            root=E.fromstring(z.read(dest))
            data=[];types={};formulas=0;errors=[]
            for row in root.find(N+"sheetData"):
                cells={}
                for c in row.findall(N+"c"):
                    ref=c.attrib["r"];idx=colnum(ref);kind=c.attrib.get("t","n");v=c.find(N+"v");value=None if v is None else v.text
                    types[kind]=types.get(kind,0)+1
                    if c.find(N+"f") is not None:formulas+=1
                    if kind=="s" and value is not None:value=strings[int(value)]
                    elif kind=="inlineStr":value="".join(t.text or "" for t in c.iter(N+"t"))
                    elif kind=="e":errors.append([ref,value])
                    if value is not None and value!="":cells[idx]=value
                if cells:data.append((int(row.attrib["r"]),cells))
            yield sheet.attrib["name"],data,types,formulas,errors
def month(s):
    if not s:return None
    m=re.fullmatch(r"(\d{4})[:/-](\d{1,2})(?:/\d{1,2})?",s.strip())
    if m and 1<=int(m[2])<=12:return f"{int(m[1]):04d}-{int(m[2]):02d}"
    m=re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})",s.strip())
    if m and 1<=int(m[1])<=12:return f"{int(m[3]):04d}-{int(m[1]):02d}"
    return None

out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
prior=pathlib.Path("results/C035/m00")
old=json.loads((prior/"receipts.json").read_text())
for line in (prior/"EVIDENCE.sha256").read_text().splitlines():
 h,n=line.split();assert hashlib.sha256((prior/n).read_bytes()).hexdigest()==h
spec=[(r["id"],r["url"],2 if r["id"]!="ADS" else 64) for r in old["sources"]]
spec += [
("CFNAI_2001_2011","https://www.chicagofed.org/-/media/publications/cfnai/cfnai-realtime-1-xlsx.xlsx?hash=C435E294FCA7CE724F4544CC7E4DF3D1&sc_lang=en",8),
("CFNAI_2012_2018","https://www.chicagofed.org/-/media/publications/cfnai/cfnai-realtime-2-xlsx.xlsx?hash=F6C0A3298692FEA8BE54958F8CF6B596&sc_lang=en",8),
("CFNAI_2019_present","https://www.chicagofed.org/-/media/publications/cfnai/cfnai-realtime-3-xlsx.xlsx?hash=92F0DA8E5219D0C6CCB92721133EADBB&sc_lang=en",8)]
def mi(s):
 y,m=map(int,s.replace(":","-").split("-"));assert 1<=m<=12;return y*12+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def audit_ppi(name,path,sha):
 oldr=next(r for r in old["sources"] if r["id"]==name)
 assert sha==oldr["sha256"],"raw source identity changed"
 books=list(read_book(path));assert len(books)==1
 sheet,data,types,formulas,errors=books[0];assert not formulas
 header=data[0][1];assert header[1].upper()=="DATE"
 cols={}
 for i,v in header.items():
  if i==1:continue
  m=re.fullmatch(name+r"(\d{2}|\d{4})M(\d{1,2})",v,re.I);assert m,v
  y=int(m[1]);y=y if len(m[1])==4 else (1900+y if y>=60 else 2000+y)
  k=int(m[2]);assert 1<=k<=12;cols[i]=y*12+k-1
 assert list(cols.values())==sorted(set(cols.values()))
 by={v:{} for v in cols.values()};prev=-1;count=0;future=0
 for _,r in data[1:]:
  ref=mi(month(r[1]));assert ref>prev;prev=ref
  for c,v in cols.items():
   val=r.get(c,"").strip()
   if val in ("","#N/A","NA"):continue
   q=Decimal(val);assert q.is_finite() and q>0
   if ref>v:future+=1;continue
   by[v][ref]=q;count+=1
 assert count==oldr["schema"]["numeric_cells"] and future==oldr["schema"]["future_cells_excluded"]
 rows=list(csv.DictReader((prior/(name+"-candidate-features.csv")).open()));assert len(rows)==322
 finite=0;maximum=0.;usable=0
 for o,row in zip(range(mi("2000-01"),mi("2026-10")+1),rows):
  v=o-1;d=by.get(v,{});ref=max((r for r in d if r<o),default=None)
  status="replaced_vintage" if mi("2014-02")<=v<=mi("2016-01") else "no_vintage" if v not in by else "no_reference" if ref is None else "stale_reference" if o-ref>6 else "usable"
  assert row["origin"]==fmt(o) and row["series"]==name and row["vintage"]==(fmt(v) if v in by else "") and row["latest_reference"]==(fmt(ref) if ref is not None else "") and row["age_months"]==(str(o-ref) if ref is not None else "") and row["status"]==status
  usable+=status=="usable"
  for col,lag,span in [("lag0",0,1),("lag1",1,1),("lag2",2,1),("lag3",3,1),("yoy",0,12)]:
   if status!="usable":assert not row[col];continue
   a=ref-lag;b=a-span
   if a not in d or b not in d or b<mi("2014-02")<=a:assert not row[col];continue
   assert row[col];value=float(Decimal(100)*(d[a]/d[b]-1));e=abs(float(row[col])-value);assert e<=1e-10,(name,row["origin"],col,e);maximum=max(maximum,e);finite+=1
 assert usable==298 and finite==1490
 return dict(sheet=sheet,numeric_cells=count,origins=len(rows),usable=usable,finite=finite,max_abs_difference_pp=maximum)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect);receipts=[];blocked=set();total=0;requests=0
for name,url,mb in spec:
 host=urllib.parse.urlsplit(url).hostname;assert host in ("www.philadelphiafed.org","www.chicagofed.org") and url.startswith("https://")
 rec=dict(id=name,url=url,status="skipped_host_stopped" if host in blocked else "pending")
 if host not in blocked:
  if requests:time.sleep(3)
  requests+=1;data=bytearray()
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"Aevral vintage archive research verification","Accept-Encoding":"identity"})
   try:resp=opener.open(req,timeout=45)
   except urllib.error.HTTPError as e:resp=e
   with resp:
    rec.update(http_status=resp.code,content_type=resp.headers.get("Content-Type"),content_length=resp.headers.get("Content-Length"),response_date=resp.headers.get("Date"))
    if resp.code!=200:raise ValueError("HTTP "+str(resp.code))
    cap=mb*1024*1024
    while len(data)<cap:
     chunk=resp.read(min(65536,cap-len(data)))
     if not chunk:break
     data.extend(chunk);total+=len(chunk)
    if len(data)==cap:raise ValueError("body_cap_reached")
   digest=hashlib.sha256(data).hexdigest()
   with zipfile.ZipFile(io.BytesIO(data)) as z:
    info=z.infolist();assert len(info)<=20000 and sum(x.file_size for x in info)<=512*1024*1024
    assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
    rec.update(member_count=len(info),expanded_bytes=sum(x.file_size for x in info))
    if name=="ADS":rec["members"]=[dict(name=x.filename,bytes=x.file_size) for x in info[:25]]
   rec["status"]="zip_verified_schema_pending"
   if name in ("PPPI","PPPIX"):
    with tempfile.TemporaryDirectory() as tmp:
     p=pathlib.Path(tmp)/"archive.xlsx";p.write_bytes(data);rec["audit"]=audit_ppi(name,p,digest)
    rec["status"]="independent_audit_passed"
   elif name.startswith("CFNAI"):
    import openpyxl
    wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
    rec["sheets"]=[]
    for ws in wb:
     sample=[]
     for row in ws.iter_rows(min_row=1,max_row=5,max_col=min(ws.max_column or 16,16),values_only=True):
      sample.append([str(x)[:100] if x is not None else None for x in row])
     rec["sheets"].append(dict(name=ws.title,rows=ws.max_row,columns=ws.max_column,header_sample=sample))
    wb.close()
  except Exception as e:
   rec.update(status="audit_or_acquisition_failed",error=f"{type(e).__name__}: {e}");blocked.add(host)
  rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 receipts.append(rec);print(name,rec["status"],flush=True)
 (out/"receipts.json").write_text(json.dumps(dict(requests=requests,body_bytes=total,sources=receipts),indent=2)+"\n")
assert requests<=6 and total<=92*1024*1024 and total+old["body_bytes"]<=128*1024*1024
print("COMPLETE",requests,total,"no fits")
