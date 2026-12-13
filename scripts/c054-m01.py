"""C054 M01 annual price inventory, fixed scope and incremental request journal."""
import csv,datetime as dt,decimal,hashlib,io,itertools,json,pathlib,re,sys,time,urllib.error,urllib.request,zipfile
from decimal import Decimal as D
UTC=dt.timezone.utc
BASE="https://data.binance.vision/data/futures/um/monthly"
SYMS=("BTCUSDT","ETHUSDT")
MONTHS=()
FAMS=("klines","markPriceKlines","indexPriceKlines")
PRICE_HEADER=("open_time","open","high","low","close","volume","close_time","quote_volume","count","taker_buy_volume","taker_buy_quote_volume","ignore")
# Explicit alternatives for documented mark/index non-price fields; no arbitrary header inference.
NONTRADE_HEADERS=(PRICE_HEADER,("open_time","open","high","low","close","ignore","close_time","ignore","ignore","ignore","ignore","ignore"),("open_time","open","high","low","close","volume","close_time","quote_asset_volume","number_of_trades","taker_buy_base_asset_volume","taker_buy_quote_asset_volume","ignore"))
TRADE_HEADERS=(PRICE_HEADER,NONTRADE_HEADERS[2])
FUND_HEADER=("calc_time","funding_interval_hours","last_funding_rate")
CAP_ZIP=2*1024*1024;CAP_CSV=8*1024*1024;CAP_CHECK=1024
DENIAL={401,403,418,429,451}
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
class ProbeError(Exception):pass

def bounds(month):
 a=dt.datetime.fromisoformat(month+"-01").replace(tzinfo=UTC)
 b=a.replace(year=a.year+1,month=1) if a.month==12 else a.replace(month=a.month+1)
 return int(a.timestamp())*1000,int(b.timestamp())*1000

def manifest():
 for s,m,f in itertools.product(SYMS,MONTHS,FAMS):
  stem=f"{s}-fundingRate-{m}" if f=="fundingRate" else f"{s}-1h-{m}"
  url=f"{BASE}/{f}/{s}/"+("" if f=="fundingRate" else "1h/")+stem+".zip"
  yield s,m,f,stem,url

def validate_price(data,family,month):
 lo,hi=bounds(month);step=3600000;expected=(hi-lo)//step
 rows=csv.reader(io.StringIO(data.decode("ascii")));first=next(rows,None)
 if first is None:raise ProbeError("empty_csv")
 header="positional"
 try:int(first[0])
 except (ValueError,IndexError):
  allowed=TRADE_HEADERS if family=="klines" else NONTRADE_HEADERS
  if tuple(first) not in allowed:raise ProbeError("unrecognized_price_header")
  header="recognized_header"
 else:rows=itertools.chain([first],rows)
 seen=set();usable=set();invalid=duplicates=count=0;prev=None
 for x in rows:
  count+=1
  try:
   if len(x)!=12:raise ValueError()
   t,end=int(x[0]),int(x[6])
   if t in seen:duplicates+=1;raise ValueError()
   seen.add(t)
   if not lo<=t<hi or (t-lo)%step or end!=t+step-1 or (prev is not None and t<=prev):raise ValueError()
   prev=t
   op,h,l,c=map(D,x[1:5])
   if not all(v.is_finite() for v in (op,h,l,c)) or not 0<l<=min(op,c)<=max(op,c)<=h:raise ValueError()
   if family=="klines":
    v,q,tb,tq=map(D,(x[5],x[7],x[9],x[10]))
    if not all(z.is_finite() for z in (v,q,tb,tq)) or not 0<=tb<=v or not 0<=tq<=q or int(x[8])<0:raise ValueError()
   usable.add(t+step)
  except (ValueError,decimal.InvalidOperation,OverflowError):invalid+=1
 status="invalid" if invalid else "complete" if len(usable)==expected else "gap"
 return dict(schema=header,timestamp_unit="ms",expected_rows=expected,rows=count,usable_rows=len(usable),missing_rows=expected-len(usable),invalid_rows=invalid,duplicate_rows=duplicates,status=status),usable

def validate_funding(data,month):
 lo,hi=bounds(month);rows=csv.reader(io.StringIO(data.decode("ascii")))
 if tuple(next(rows,[]))!=FUND_HEADER:raise ProbeError("unrecognized_funding_header")
 prev=None;seen=set();usable=set();hist={};count=invalid=duplicate=mismatch=adjacent=0
 for x in rows:
  count+=1
  try:
   if len(x)!=3:raise ValueError()
   t,interval=int(x[0]),int(x[1]);rate=D(x[2])
   if t in seen:duplicate+=1;raise ValueError()
   seen.add(t)
   if not lo<=t<hi or not 1<=interval<=24 or not rate.is_finite() or (prev is not None and t<=prev):raise ValueError()
   if prev is not None:
    adjacent+=1
    if t-prev!=interval*3600000:mismatch+=1
   prev=t;usable.add(t);hist[interval]=hist.get(interval,0)+1
  except (ValueError,decimal.InvalidOperation,OverflowError):invalid+=1
 return dict(schema="calc_time_funding_interval_hours_last_funding_rate",timestamp_unit="ms",rows=count,usable_rows=len(usable),invalid_rows=invalid,duplicate_rows=duplicate,adjacent_pairs=adjacent,interval_mismatches=mismatch,interval_histogram=json.dumps(hist,sort_keys=True,separators=(",",":")),status="invalid" if invalid or not usable else "semantic_unverified"),set()

def unpack(b,stem):
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  a=z.infolist()
  if len(a)!=1 or a[0].filename!=stem+".csv" or a[0].file_size>CAP_CSV:raise ProbeError("unexpected_zip_member_or_size")
  with z.open(a[0]) as stream:data=stream.read(CAP_CSV+1)
  if len(data)>CAP_CSV or len(data)!=a[0].file_size:raise ProbeError("csv_size_mismatch")
  return data

def write(out,name,fields,rows):
 with (out/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)

def main(out,year):
 global MONTHS
 assert year in range(2020,2025)
 MONTHS=tuple(f"{year}-{m:02d}" for m in range(1,13))
 with pathlib.Path("results/C054/m00/receipts.csv").open(newline="") as f:
  pinned={r["url"]:r["observed_sha256"] for r in csv.DictReader(f) if r["family"] in FAMS and r["month"].startswith(str(year))}
 assert len(pinned)==(6 if year in (2020,2024) else 0)
 out.mkdir(parents=True,exist_ok=True);opener=urllib.request.build_opener(NoRedirect())
 receipts=[];requests=[];matches={};blocked=False;last=0.;downloaded=0
 def journal():
  tmp=out/"journal.tmp"
  tmp.write_text(json.dumps(dict(year=year,requests=requests,received_bytes=downloaded,access_stop=blocked),sort_keys=True)+"\n")
  tmp.replace(out/"journal.json")
 journal()
 def fetch(url,kind,cap):
  nonlocal blocked,last,downloaded
  rec=dict(url=url,kind=kind,status="skipped",http_status="",bytes=0,error="")
  requests.append(rec)
  if blocked:rec["error"]="prior_access_denial";journal();return None
  time.sleep(max(0.,1.-(time.monotonic()-last)));last=time.monotonic()
  rec["status"]="attempted";journal()
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"Aevral-public-noncommercial-research/0.1","Accept-Encoding":"identity"})
   with opener.open(req,timeout=15) as response:
    rec["http_status"]=response.status
    if response.status!=200:raise ProbeError("unexpected_http_status")
    # Hard transfer cap: an unframed body exactly at the cap is rejected.
    size=response.headers.get("Content-Length")
    if size is not None and not 0<=int(size)<=cap:raise ProbeError("response_cap")
    b=response.read(cap);rec["bytes"]=len(b);downloaded+=len(b)
    if size is not None and len(b)!=int(size):raise ProbeError("response_length")
    if size is None and len(b)==cap:raise ProbeError("response_cap_unconfirmed")
    rec["status"]="ok";journal();return b
  except urllib.error.HTTPError as e:
   rec["http_status"]=e.code;rec["error"]="http_"+str(e.code)
   rec["status"]="access_denied" if e.code in DENIAL else "absent" if e.code==404 else "failed"
   if e.code in DENIAL:blocked=True
   e.close()
  except (OSError,ValueError,ProbeError) as e:
   rec["status"]="failed";rec["error"]=type(e).__name__
  journal();return None
 for s,m,f,stem,url in manifest():
  r=dict(symbol=s,month=m,family=f,url=url,status="failed",error="")
  receipts.append(r);key=(s,m,f)
  checksum=fetch(url+".CHECKSUM","checksum",CAP_CHECK)
  if checksum is None:
   r["status"]="access" if blocked else "absent" if requests[-1]["status"]=="absent" else "failed"
   r["error"]=requests[-1]["error"]
   requests.append(dict(url=url,kind="zip",status="skipped",http_status="",bytes=0,error="checksum_unavailable"))
   journal();continue
  try:
   parts=checksum.decode("ascii").strip().split()
   if len(parts)!=2 or not re.fullmatch("[0-9a-fA-F]{64}",parts[0]) or parts[1].lstrip("*")!=stem+".zip":raise ProbeError("invalid_checksum_receipt")
   r["published_sha256"]=parts[0].lower()
   if url in pinned and r["published_sha256"]!=pinned[url]:raise ProbeError("pinned_revision_mismatch")
  except (UnicodeError,ProbeError) as e:
   r["status"]="checksum";r["error"]=str(e) if isinstance(e,ProbeError) else "invalid_checksum_encoding"
   requests.append(dict(url=url,kind="zip",status="skipped",http_status="",bytes=0,error="checksum_invalid"))
   journal();continue
  b=fetch(url,"zip",CAP_ZIP)
  if b is None:
   r["status"]="access" if blocked else "absent" if requests[-1]["status"]=="absent" else "failed"
   r["error"]=requests[-1]["error"];continue
  r["zip_bytes"]=len(b);r["observed_sha256"]=hashlib.sha256(b).hexdigest()
  if r["observed_sha256"]!=r["published_sha256"]:
   r["status"]="checksum";r["error"]="sha256_mismatch";continue
  try:
   data=unpack(b,stem);r["csv_bytes"]=len(data)
   info,valid=validate_funding(data,m) if f=="fundingRate" else validate_price(data,f,m)
   r.update(info);matches[key]=valid
  except (ProbeError,UnicodeError,zipfile.BadZipFile,RuntimeError,OSError,ValueError) as e:
   r["status"]="schema";r["error"]=str(e) if isinstance(e,ProbeError) else type(e).__name__
 assert len(receipts)==72 and len(requests)==144 and downloaded<=72*(CAP_ZIP+CAP_CHECK)
 intersections=[]
 for s,m in itertools.product(SYMS,MONTHS):
  keys=[(s,m,f) for f in FAMS[:3]]
  values=[matches.get(k) for k in keys]
  intersections.append(dict(symbol=s,month=m,trade_hours="" if values[0] is None else len(values[0]),mark_hours="" if values[1] is None else len(values[1]),index_hours="" if values[2] is None else len(values[2]),matched_hours=len(set.intersection(*values)) if all(v is not None for v in values) else "",status="verified_intersection" if all(v is not None for v in values) else "unavailable"))
 fields="symbol month family url published_sha256 observed_sha256 zip_bytes csv_bytes schema timestamp_unit expected_rows rows usable_rows missing_rows invalid_rows duplicate_rows adjacent_pairs interval_mismatches interval_histogram status error".split()
 write(out,"receipts.csv",fields,receipts)
 write(out,"requests.csv","url kind status http_status bytes error".split(),requests)
 write(out,"intersections.csv","symbol month trade_hours mark_hours index_hours matched_hours status".split(),intersections)
 family=[]
 for f in FAMS:
  rs=[r for r in receipts if r["family"]==f]
  for status in sorted({r["status"] for r in rs}):family.append(dict(family=f,status=status,count=sum(r["status"]==status for r in rs)))
 write(out,"lanes.csv",["family","status","count"],family)
 complete=sum(r["status"]=="complete" for r in receipts)
 matched=sum(int(r["matched_hours"] or 0) for r in intersections)
 expected=sum((bounds(m)[1]-bounds(m)[0])//3600000 for m in MONTHS)*2
 attempted=sum(r["status"]!="skipped" for r in requests)
 gate=f"{'PASS_PRICE_YEAR' if complete==72 and matched==expected and not blocked else 'FAIL_PRICE_YEAR'} {year} {complete} 72 {matched} {expected} REQUESTS {attempted} zero fits"
 (out/"gate.log").write_text(gate+"\n");print(gate)
 (out/"budget.json").write_text(json.dumps(dict(attempted=attempted,skipped=144-attempted,received_bytes=downloaded,access_stop=blocked),sort_keys=True)+"\n")

def selftest():
 global MONTHS
 MONTHS=tuple(f"2020-{m:02d}" for m in range(1,13))
 assert len(list(manifest()))==72 and len({v[-1] for v in manifest()})==72
 lo,_=bounds("2020-01")
 row=f"{lo},2,3,1,2,5,{lo+3599999},10,1,2,4,0\n"
 r,v=validate_price(row.encode(),"klines","2020-01");assert r["status"]=="gap" and len(v)==1
 r,v=validate_price((row+row).encode(),"klines","2020-01");assert r["status"]=="invalid" and r["duplicate_rows"]==1
 r,v=validate_price(row.replace(",2,3,1,2,",",2,1,3,2,").encode(),"klines","2020-01");assert r["invalid_rows"]==1
 data=(",".join(FUND_HEADER)+f"\n{lo},8,0.001\n{lo+28800000},8,-0.002\n").encode()
 r,v=validate_funding(data,"2020-01");assert r["status"]=="semantic_unverified" and r["interval_mismatches"]==0
 try:validate_funding(b"unknown,header,fields\n","2020-01")
 except ProbeError:pass
 else:raise AssertionError("schema accepted")
 print("PASS_C054_ANNUAL_SYNTHETIC")

if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 else:
  assert len(sys.argv)==3
  main(pathlib.Path(sys.argv[2]),int(sys.argv[1]))
