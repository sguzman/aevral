"""Bounded official static vintage acquisition; no raw redistribution."""
import csv,datetime as dt,hashlib,io,json,math,pathlib,re,sys,time,urllib.error,urllib.request,zipfile
from decimal import Decimal
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
spec=[
("PPPI","https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/pppiMvMd.xlsx?hash=D9C0D4D0B10B4BAD222AC0526EB5D9AD&sc_lang=en"),
("PPPIX","https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/pppixMvMd.xlsx?hash=4BE076592632AD83EAC6802A38E6F9F3&sc_lang=en"),
("ADS","https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/ads/ADS_All_Vintages-zip.zip?hash=4E6B77E5055CA510D1E653F4DD7395C2&la=en&sc_lang=en")]
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
def mi(s):
 m=re.fullmatch(r"(\d{4})[:-](\d{1,2})",str(s).strip());assert m,s
 y,k=map(int,m.groups());assert 1<=k<=12;return 12*y+k-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def vintage(s,name):
 m=re.fullmatch(name+r"(\d{2}|\d{4})M(\d{1,2})",str(s).strip(),re.I);assert m,s
 y=int(m[1]);y=y if len(m[1])==4 else (1900+y if y>=60 else 2000+y);k=int(m[2]);assert 1<=k<=12;return y*12+k-1
def month(s):
 if isinstance(s,(dt.datetime,dt.date)):return s.year*12+s.month-1
 return mi(s)
def ppi(name,data):
 import openpyxl
 wb=openpyxl.load_workbook(io.BytesIO(data),read_only=True,data_only=True)
 assert len(wb.sheetnames)==1
 ws=wb.active;rows=ws.iter_rows(values_only=True);header=list(next(rows))
 while header and header[-1] is None:header.pop()
 assert str(header[0]).upper()=="DATE"
 cols=[vintage(v,name) for v in header[1:]];assert cols==sorted(set(cols))
 by={v:{} for v in cols};previous=-1;numeric=0;excluded=0
 for row in rows:
  if all(v is None for v in row):continue
  ref=month(row[0]);assert ref>previous;previous=ref
  for v,x in zip(cols,row[1:]):
   if x is None or str(x).strip() in ("","#N/A","NA"):continue
   q=float(x);assert math.isfinite(q) and q>0
   if ref>v:excluded+=1;continue
   by[v][ref]=q;numeric+=1
 wb.close()
 def growth(d,a,b):
  if a not in d or b not in d or b<mi("2014-02")<=a:return ""
  return format(100*(d[a]/d[b]-1),".17g")
 result=[]
 for o in range(mi("2000-01"),mi("2026-10")+1):
  v=o-1;d=by.get(v,{});r=max((r for r in d if r<o),default=None);status="usable"
  if mi("2014-02")<=v<=mi("2016-01"):status="replaced_vintage"
  elif v not in by:status="no_vintage"
  elif r is None:status="no_reference"
  elif o-r>6:status="stale_reference"
  vals=[growth(d,r-l,r-l-1) for l in range(4)]+[growth(d,r,r-12)] if status=="usable" else [""]*5
  result.append([fmt(o),name,fmt(v) if v in by else "",fmt(r) if r is not None else "",o-r if r is not None else "",status,*vals])
 assert len(result)==322
 with (out/(name+"-candidate-features.csv")).open("w",newline="") as f:
  w=csv.writer(f);w.writerow(["origin","series","vintage","latest_reference","age_months","status","lag0","lag1","lag2","lag3","yoy"]);w.writerows(result)
 return dict(sheet=ws.title,vintages=len(cols),first_vintage=fmt(cols[0]),last_vintage=fmt(cols[-1]),numeric_cells=numeric,future_cells_excluded=excluded,usable_origins=sum(r[5]=="usable" for r in result),finite_features=sum(bool(x) for r in result for x in r[6:]))
receipts=[];blocked=False;used=total=0
for name,url in spec:
 rec=dict(id=name,url=url,status="skipped_host_blocked" if blocked else "pending")
 if not blocked:
  if used:time.sleep(3)
  used+=1;data=bytearray()
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"Aevral research vintage archive acquisition","Accept-Encoding":"identity"})
   try:resp=opener.open(req,timeout=45)
   except urllib.error.HTTPError as e:resp=e
   with resp:
    rec.update(http_status=resp.code,content_type=resp.headers.get("Content-Type"),location=resp.headers.get("Location"),response_date=resp.headers.get("Date"))
    if resp.code!=200:raise ValueError("HTTP "+str(resp.code))
    cap=min(16*1024*1024,48*1024*1024-total)
    while len(data)<cap:
     chunk=resp.read(min(65536,cap-len(data)))
     if not chunk:break
     data.extend(chunk);total+=len(chunk)
    assert len(data)<cap and data[:2]==b"PK"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
     info=z.infolist();assert len(info)<=10000 and sum(x.file_size for x in info)<=256*1024*1024
     assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
     rec["member_count"]=len(info);rec["expanded_bytes"]=sum(x.file_size for x in info)
     if name=="ADS":rec["members"]=[{"name":x.filename,"bytes":x.file_size} for x in info[:40]]
    rec["status"]="zip_verified"
    if name!="ADS":
     try:rec["schema"]=ppi(name,bytes(data));rec["status"]="provisional_features"
     except Exception as e:rec.update(status="schema_unverified",schema_error=f"{type(e).__name__}: {e}")
   rec.update(body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
  except Exception as e:
   rec.update(status="probe_failure",error=f"{type(e).__name__}: {e}",body_bytes=len(data),sha256=hashlib.sha256(data).hexdigest());blocked=True
 receipts.append(rec);print(name,rec["status"],flush=True)
 (out/"receipts.json").write_text(json.dumps(dict(requests=used,body_bytes=total,sources=receipts),indent=2)+"\n")
assert used<=3 and total<=48*1024*1024
print("ACQUISITION_COMPLETE",used,total,"no fits")
