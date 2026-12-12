"""C046 M00: bounded provenance-only probe. No raw data retained."""
import csv, datetime as dt, decimal, hashlib, io, itertools, pathlib, re, sys, urllib.request, zipfile
from decimal import Decimal as D
UTC=dt.timezone.utc
base="https://data.binance.vision/data/spot/monthly/klines"
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def fetch(url,cap):
 req=urllib.request.Request(url,headers={"User-Agent":"Aevral-public-research/0.1"})
 with urllib.request.urlopen(req,timeout=15) as r:
  assert r.status==200
  b=r.read(cap+1)
  if len(b)>cap:raise ValueError("response cap exceeded")
  return b
def month_bounds(month):
 a=dt.datetime.fromisoformat(month+"-01").replace(tzinfo=UTC)
 b=a.replace(year=a.year+1,month=1) if a.month==12 else a.replace(month=a.month+1)
 return int(a.timestamp()),int(b.timestamp())
fields=["symbol","interval","month","url","published_sha256","observed_sha256","zip_bytes","csv_bytes","timestamp_unit","expected_rows","rows","missing_rows","invalid_rows","status","error"]
passed=0
with (out/"receipts.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader()
 for symbol,interval,month in itertools.product(("BTCUSDT","ETHUSDT"),("5m","1h"),("2020-01","2024-12","2025-01")):
  name=f"{symbol}-{interval}-{month}";url=f"{base}/{symbol}/{interval}/{name}.zip"
  lo,hi=month_bounds(month);seconds={"5m":300,"1h":3600}[interval]
  unit=1000000 if month>="2025-01" else 1000
  expected=(hi-lo)//seconds
  r=dict(symbol=symbol,interval=interval,month=month,url=url,timestamp_unit="us" if unit==1000000 else "ms",expected_rows=expected,status="failed")
  try:
   checksum=fetch(url+".CHECKSUM",1024).decode("ascii").strip().split()
   if len(checksum)!=2 or not re.fullmatch("[0-9a-fA-F]{64}",checksum[0]) or checksum[1].lstrip("*")!=name+".zip":raise ValueError("unexpected checksum receipt")
   r["published_sha256"]=checksum[0].lower()
   b=fetch(url,2*1024*1024);r["zip_bytes"]=len(b);r["observed_sha256"]=hashlib.sha256(b).hexdigest()
   if r["published_sha256"]!=r["observed_sha256"]:raise ValueError("sha256 mismatch")
   with zipfile.ZipFile(io.BytesIO(b)) as z:
    members=z.infolist()
    if len(members)!=1 or members[0].filename!=name+".csv" or members[0].file_size>8*1024*1024:raise ValueError("unexpected ZIP member or size")
    data=z.read(members[0]);r["csv_bytes"]=len(data)
   seen=set();rows=invalid=0;prev=None
   for x in csv.reader(io.StringIO(data.decode("ascii"))):
    rows+=1
    try:
     if len(x)!=12:raise ValueError("column count")
     t=int(x[0]);end=int(x[6]);step=seconds*unit
     if not lo*unit<=t<hi*unit or (t-lo*unit)%step or end!=t+step-1 or t in seen:raise ValueError("timestamp")
     if prev is not None and t<=prev:raise ValueError("ordering")
     prev=t;seen.add(t)
     op,h,l,c,v,q,tb,tq=map(D,[x[1],x[2],x[3],x[4],x[5],x[7],x[9],x[10]])
     if not all(y.is_finite() for y in (op,h,l,c,v,q,tb,tq)):raise ValueError("nonfinite")
     if not 0<l<=min(op,c)<=max(op,c)<=h or not 0<=tb<=v or not 0<=tq<=q or int(x[8])<0:raise ValueError("invalid OHLCV")
    except (ValueError,decimal.InvalidOperation,OverflowError):
     invalid+=1
   r.update(rows=rows,missing_rows=expected-len(seen),invalid_rows=invalid)
   if rows!=expected or len(seen)!=expected or invalid:raise ValueError("coverage or row validation failed")
   r["status"]="passed";passed+=1
  except Exception as e:
   r["error"]=f"{type(e).__name__}: {e}"[:500]
  w.writerow(r);f.flush()
print(f"PROBE {passed}/12 complete archives; no raw persistence; zero fitted models")
(out/"gate.log").write_text(f"{'PASS' if passed==12 else 'FAIL'} {passed} 12 zero fits\n")
