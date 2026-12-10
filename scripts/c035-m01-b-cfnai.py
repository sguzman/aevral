"""C035 M01-B: exact source identity, two XLSX readers, release-date alignment."""
import csv,datetime as dt,hashlib,io,json,math,pathlib,posixpath,re,sys,tempfile,time,urllib.error,urllib.request,zipfile,xml.etree.ElementTree as E
from collections import defaultdict,Counter
import openpyxl
from openpyxl.utils.datetime import from_excel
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
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
prior=pathlib.Path("results/C035/m01-a");old=json.loads((prior/"receipts.json").read_text())
for line in (prior/"EVIDENCE.sha256").read_text().splitlines():
 h,n=line.split();assert hashlib.sha256((prior/n).read_bytes()).hexdigest()==h
spec=[r for r in old["sources"] if r["id"].startswith("CFNAI")];assert len(spec)==3
def mi(d):return 12*d.year+d.month-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def date(x,epoch,month_only=False):
 if isinstance(x,dt.datetime):return x.date()
 if isinstance(x,dt.date):return x
 s=str(x).strip()
 if not s or s in ("None","#N/A","NA","N/A"):raise ValueError("missing date")
 if month_only:
  m=re.fullmatch(r"(\d{4})[-:mM/]?(0[1-9]|1[0-2])",s)
  if m:return dt.date(int(m[1]),int(m[2]),1)
 for f in ("%Y-%m-%d","%Y-%m-%d %H:%M:%S","%m/%d/%Y","%m/%d/%y","%Y-%m","%Y:%m","%b %Y","%B %Y","%b-%y","%b-%Y","%B-%Y","%m/%Y"):
  try:return dt.datetime.strptime(s,f).date()
  except ValueError:pass
 try:
  d=from_excel(float(s),epoch)
  if isinstance(d,dt.datetime):return d.date()
 except (ValueError,TypeError,OverflowError):pass
 raise ValueError("unrecognized date "+s[:80])
def norm(x):return "" if x is None else str(x).strip()
def parse(sheets,epoch):
 cal=defaultdict(set);columns={};cells={};skips=Counter();notes={}
 for name,rows in sheets:
  if name=="release_dates":
   head=None
   for _,row in rows:
    low={norm(v).lower():k for k,v in row.items()}
    if {"release_date","cfnai_month","as_of_date"}<=set(low):
     head=low;break
   assert head is not None,"no release-date table header"
   found=False
   for _,row in rows:
    low={norm(v).lower():k for k,v in row.items()}
    if {"release_date","cfnai_month","as_of_date"}<=set(low):found=True;continue
    if not found:continue
    rv=row.get(head["release_date"]);mv=row.get(head["cfnai_month"]);av=row.get(head["as_of_date"])
    if all(norm(v)=="" for v in (rv,mv,av)):continue
    try:d=date(rv,epoch);m=mi(date(mv,epoch,True));a=date(av,epoch)
    except ValueError:
     skips["unparseable_calendar_row"]+=1;continue
    if a>d or m>=mi(d):skips["inconsistent_calendar_row"]+=1;continue
    cal[m].add((d.isoformat(),a.isoformat()))
   assert cal,"empty release calendar"
   continue
  if name not in ("cfnai_realtime","P&I","EU&H","C&H","SO&I","Diffusion"):continue
  _,header=rows[0];c={}
  for j,v in header.items():
   if j==1 or norm(v)=="":continue
   match=re.fullmatch(r"(CF3|CF|DIFF|PI|EUH|CH|SOI)(1[0-2]|[1-9])(\d{4})",norm(v),re.I)
   if not match:raise ValueError("unknown series header "+norm(v))
   tag=match[1].upper();m=int(match[3])*12+int(match[2])-1
   key=(tag,m);assert key not in columns,("duplicate header",key)
   columns[key]=name;c[j]=key
  assert c
  prev=-1
  for _,row in rows[1:]:
   if not norm(row.get(1)):
    if any(norm(row.get(j)) not in ("","#N/A","NA","N/A") for j in c):raise ValueError("nonempty row without reference date")
    continue
   try:ref=mi(date(row[1],epoch,True))
   except ValueError:
    if any(norm(row.get(j)) not in ("","#N/A","NA","N/A") for j in c):raise
    continue
   assert ref>prev,(name,ref,prev);prev=ref
   for j,(tag,m) in c.items():
    raw=norm(row.get(j))
    if raw in ("","#N/A","NA","N/A"):continue
    val=float(raw);assert math.isfinite(val)
    if ref>m:skips["future_reference_cells"]+=1;continue
    key=(tag,m,ref);assert key not in cells;cells[key]=val
  notes[name]=len(c)
 assert columns and cells and cal
 return dict(cal),columns,cells,dict(skips),notes
def compare_book(data):
 wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
 epoch=wb.epoch
 def open_rows():
  for ws in wb:
   yield ws.title,[(i,{j:v for j,v in enumerate(row,1) if v is not None and v!=""}) for i,row in enumerate(ws.iter_rows(values_only=True),1) if any(v is not None and v!="" for v in row)]
 a=parse(open_rows(),epoch);wb.close()
 with tempfile.TemporaryDirectory() as td:
  p=pathlib.Path(td)/"source.xlsx";p.write_bytes(data)
  b=parse(((n,rows) for n,rows,*_ in read_book(p)),epoch)
 assert a==b,"independent readers differ"
 return a
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
receipts=[];total=0;blocked=False;calendar=defaultdict(set);cols={};vals={}
for item in spec:
 rec=dict(id=item["id"],url=item["url"],status="skipped_host_stopped" if blocked else "pending")
 if not blocked:
  if receipts:time.sleep(3)
  data=bytearray()
  try:
   req=urllib.request.Request(item["url"],headers={"User-Agent":"Aevral real-time source verification","Accept-Encoding":"identity"})
   try:resp=opener.open(req,timeout=45)
   except urllib.error.HTTPError as e:resp=e
   with resp:
    rec.update(http_status=resp.code,content_length=resp.headers.get("Content-Length"))
    if resp.code!=200:raise ValueError("HTTP "+str(resp.code))
    cap=8*1024*1024
    while len(data)<cap:
     chunk=resp.read(min(65536,cap-len(data)))
     if not chunk:break
     data.extend(chunk);total+=len(chunk)
    assert len(data)<cap,"body cap reached"
   assert hashlib.sha256(data).hexdigest()==item["sha256"] and len(data)==item["body_bytes"],"source identity changed"
   with zipfile.ZipFile(io.BytesIO(data)) as z:
    assert len(z.infolist())<=1000 and sum(x.file_size for x in z.infolist())<=256*1024*1024 and z.testzip() is None
   cal,c,v,skips,notes=compare_book(bytes(data))
   assert all(k not in cols for k in c),"overlapping vintage columns"
   assert all(k not in vals for k in v),"overlapping vintage cells"
   for k,x in cal.items():calendar[k].update(x)
   cols.update(c);vals.update(v)
   rec.update(status="independent_readers_passed",calendar_months=len(cal),columns=len(c),numeric_cells=len(v),excluded=skips,sheets=notes)
  except Exception as e:rec.update(status="failed",error=f"{type(e).__name__}: {e}");blocked=True
  rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 receipts.append(rec);print(rec["id"],rec["status"],flush=True)
 (out/"receipts.json").write_text(json.dumps(dict(requests=sum("body_bytes" in x for x in receipts),body_bytes=total,sources=receipts),indent=2)+"\n")
assert total<=24*1024*1024 and 102830172+total<=128*1024*1024
def write(path,head,rows):
 with path.open("w",newline="") as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
write(out/"release-calendar.csv",["data_month","release_date","as_of_date","ambiguous_release"],([fmt(m),d,a,int(len({x[0] for x in dates})>1)] for m,dates in sorted(calendar.items()) for d,a in sorted(dates)))
report={}
for tag in ("CF","CF3","DIFF","PI","EUH","CH","SOI"):
 rows=[]
 for o in range(2000*12,2026*12+10):
  origin=fmt(o)+"-01"
  known=[m for m,ds in calendar.items() if any(d<origin for d,a in ds)]
  m=max(known,default=None);d="";a="";status="usable"
  if m is None:status="no_calendar"
  else:
   dates=calendar[m]
   if len({x[0] for x in dates})!=1:status="ambiguous_release"
   else:
    d=next(iter(dates))[0];a=max(x[1] for x in dates)
    assert d<origin and a<=d and m<o
    if o-m>6:status="stale_reference"
    elif (tag,m) not in cols:status="no_vintage"
    elif (tag,m,m) not in vals:status="no_anchor"
  x=[vals.get((tag,m,m-l)) for l in range(4)] if status=="usable" else [None]*4
  change=x[0]-x[1] if x[0] is not None and x[1] is not None else None
  rows.append([fmt(o),tag,fmt(m) if m is not None else "",d,a,o-m if m is not None else "",status,*x,change])
 assert len(rows)==322
 finite=sum(x is not None for r in rows for x in r[7:])
 if finite:
  write(out/(tag+"-candidate-features.csv"),["origin","series","data_month","release_date","as_of_date","age_months","status","lag0","lag1","lag2","lag3","change1"],rows)
 report[tag]=dict(finite=finite,statuses=dict(Counter(r[6] for r in rows)))
(out/"coverage.json").write_text(json.dumps(report,indent=2)+"\n")
print("CFNAI_SOURCE_COMPLETE",json.dumps(report,sort_keys=True),"no fits")
