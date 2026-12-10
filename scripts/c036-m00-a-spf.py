"""C036 M00-A: bounded public SPF source acquisition, exact release calendar, dual readers."""
import csv,datetime as dt,hashlib,io,json,math,pathlib,posixpath,re,sys,tempfile,time,urllib.error,urllib.request,zipfile,xml.etree.ElementTree as E
import openpyxl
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
spec=[
("calendar","https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-release-dates.txt",1),
("CPI","https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Median_CPI_Level.xlsx?hash=33EB44A05F94755784AAA8D7E71AD1DB&sc_lang=en",4),
("CORECPI","https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/data-files/files/Median_CORECPI_Level.xlsx?hash=62D40007994C18991419F9F1B06923E4&sc_lang=en",4)]
def write(p,head,rows):
 with p.open("w",newline="") as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
def dates(data):
 text=data.decode("utf-8-sig");year=None;rows={}
 for line in text.splitlines():
  m=re.match(r"^\s*(?:(\d{4})\s+)?Q([1-4])\s+(\d+/\d+/\d{2,4})\**\s+(\d+/\d+/\d{2,4})\**\s*$",line)
  if not m:continue
  if m[1]:year=int(m[1])
  assert year is not None
  q=int(m[2])
  if not 2000<=year<=2020:continue
  def parse(x):return dt.datetime.strptime(x,"%m/%d/%Y" if len(x.split("/")[-1])==4 else "%m/%d/%y").date()
  deadline,release=map(parse,m.groups()[2:]);assert deadline<=release and (year,q) not in rows
  assert release.year==year and (release.month-1)//3+1==q
  rows[year,q]=(deadline.isoformat(),release.isoformat())
 assert len(rows)==84 and set(rows)=={(y,q) for y in range(2000,2021) for q in range(1,5)}
 write(out/"release-calendar.csv",["year","quarter","deadline","release_date"],([y,q,*v] for (y,q),v in sorted(rows.items())))
 return rows
def norm(v):return "" if v is None else str(v).strip()
def parse_book(sheets,tag):
 found=[];meta=[]
 for name,rows in sheets:
  head=None
  for i,r in rows[:20]:
   h={norm(v).upper():k for k,v in r.items()}
   if "YEAR" in h and "QUARTER" in h:
    head=(i,h);break
  meta.append(dict(sheet=name,nonempty_rows=len(rows),header=[] if head is None else sorted(head[1],key=head[1].get)))
  if head is None:continue
  i,h=head;fields=[tag+str(k) for k in range(2,7)]
  if not all(k in h for k in fields):continue
  result={}
  for j,r in rows:
   if j<=i:continue
   try:y=int(float(norm(r.get(h["YEAR"]))));q=int(float(norm(r.get(h["QUARTER"]))))
   except ValueError:continue
   if not 2000<=y<=2020:continue
   assert 1<=q<=4 and (y,q) not in result
   vals=[]
   for k in fields:
    x=norm(r.get(h[k]))
    if x.upper() in ("","#N/A","N/A","NA","#VALUE!"):vals.append(None)
    else:
     v=float(x);assert math.isfinite(v);vals.append(v)
   result[y,q]=tuple(vals)
  found.append((name,fields,result))
 assert len(found)==1,("unexpected forecast table count",len(found),meta)
 return found[0],meta
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect);receipts=[];total=0;blocked=False;calendar={}
for tag,url,mb in spec:
 rec=dict(id=tag,url=url,status="skipped_host_stopped" if blocked else "pending")
 if not blocked:
  if receipts:time.sleep(3)
  data=bytearray()
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"Aevral professional forecast research archive","Accept-Encoding":"identity"})
   try:resp=opener.open(req,timeout=45)
   except urllib.error.HTTPError as e:resp=e
   with resp:
    rec.update(http_status=resp.code,content_length=resp.headers.get("Content-Length"),content_type=resp.headers.get("Content-Type"))
    if resp.code!=200:raise ValueError("HTTP "+str(resp.code))
    cap=mb*1024*1024
    while len(data)<cap:
     chunk=resp.read(min(65536,cap-len(data)))
     if not chunk:break
     data.extend(chunk);total+=len(chunk)
    assert len(data)<cap,"body cap reached"
   if tag=="calendar":
    calendar=dates(bytes(data));rec.update(status="calendar_verified",preassessment_surveys=len(calendar))
   else:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
     assert len(z.infolist())<=1000 and sum(x.file_size for x in z.infolist())<=64*1024*1024 and z.testzip() is None
    wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
    rec["sheets"]=[dict(sheet=ws.title,rows=ws.max_row,columns=ws.max_column,header=[norm(x)[:80] for x in next(ws.iter_rows(max_row=1,max_col=min(ws.max_column or 32,32),values_only=True))]) for ws in wb]
    a,meta=parse_book(((ws.title,[(i,{j:v for j,v in enumerate(row,1) if v is not None and v!=""}) for i,row in enumerate(ws.iter_rows(values_only=True),1) if any(v is not None and v!="" for v in row)]) for ws in wb),tag);wb.close()
    with tempfile.TemporaryDirectory() as td:
     p=pathlib.Path(td)/"source.xlsx";p.write_bytes(data)
     b,_=parse_book(((n,rows) for n,rows,*_ in read_book(p)),tag)
    assert a==b,"workbook reader mismatch"
    name,fields,rows=a;assert set(rows)<=set(calendar)
    records=[]
    for (y,q),values in sorted(rows.items()):
     deadline,release=calendar[y,q]
     for h,v in zip(fields,values):records.append([tag,y,q,deadline,release,h,v])
    write(out/(tag+"-candidate-forecasts.csv"),["series","survey_year","survey_quarter","deadline","release_date","original_header","forecast_annualized_pp"],records)
    rec.update(status="independent_readers_passed",worksheet=name,forecast_rows=len(rows),candidate_slots=len(records),finite=sum(r[-1] is not None for r in records))
  except Exception as e:rec.update(status="failed",error=f"{type(e).__name__}: {e}");blocked=True
  rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
 receipts.append(rec);print(tag,rec["status"],flush=True)
 (out/"receipts.json").write_text(json.dumps(dict(requests=sum("body_bytes" in r for r in receipts),body_bytes=total,sources=receipts),indent=2)+"\n")
assert total<=9*1024*1024
print("SOURCE_BATCH_COMPLETE",total,"no fits or realized outcomes")
