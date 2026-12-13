"""C054 M02 pinned futures restoration. No normalized rows in evidence."""
import csv,datetime as dt,decimal,hashlib,importlib.util,io,itertools,json,pathlib,sys,time,urllib.request,urllib.error
from decimal import Decimal as D
spec=importlib.util.spec_from_file_location("inventory",pathlib.Path(__file__).with_name("c054-m01.py"))
inventory=importlib.util.module_from_spec(spec);spec.loader.exec_module(inventory)
out,raw=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True);raw.mkdir(parents=True,exist_ok=True)
SYMS=("BTCUSDT","ETHUSDT");FAMS=("klines","markPriceKlines","indexPriceKlines")
def read(p):
 with pathlib.Path(p).open(newline="") as f:return list(csv.DictReader(f))
def write(name,head,rows):
 with (out/name).open("w",newline="") as f:
  w=csv.writer(f,lineterminator="\n");w.writerow(head);w.writerows(rows)
def canon(x):return format(D(x).normalize(),"f") if D(x) else "0"
pins=[r for y in range(2020,2025) for r in read(f"results/C054/m01/{y}/receipts.csv")]
parents={(r["symbol"],r["month"]):r for y in range(2020,2025) for r in read(f"results/C054/m01/{y}/intersections.csv")}
months=[f"{y}-{m:02d}" for y in range(2020,2025) for m in range(1,13)]
expected=set(itertools.product(SYMS,months,FAMS))
assert len(pins)==360 and {(r["symbol"],r["month"],r["family"]) for r in pins}==expected
assert len(parents)==120 and all(r["status"] in ("complete","gap") and r["published_sha256"]==r["observed_sha256"] for r in pins)
# Sort symbol/family/month to permit strictly chronological per-file output.
pins.sort(key=lambda r:(SYMS.index(r["symbol"]),FAMS.index(r["family"]),r["month"]))
opener=urllib.request.build_opener(inventory.NoRedirect())
journal=[];received=0;last=None
def checkpoint():
 tmp=out/"journal.tmp";tmp.write_text(json.dumps(dict(requests=journal,received_bytes=received),sort_keys=True)+"\n");tmp.replace(out/"journal.json")
checkpoint()
def fetch(url):
 global received,last
 if last is not None:time.sleep(max(0,1-(time.monotonic()-last)))
 last=time.monotonic();assert len(journal)<360
 rec=dict(url=url,status="attempted",bytes=0);journal.append(rec);checkpoint()
 try:
  with opener.open(urllib.request.Request(url,headers={"User-Agent":"Aevral-public-noncommercial-research/0.1","Accept-Encoding":"identity"}),timeout=15) as f:
   assert f.status==200
   size=f.headers.get("Content-Length");cap=2097152
   assert size is None or 0<=int(size)<=cap
   b=f.read(cap);rec["bytes"]=len(b);received+=len(b)
   assert (size is not None and len(b)==int(size)) or (size is None and len(b)<cap)
   rec["status"]="ok";checkpoint();return b
 except Exception as e:
  rec["status"]="failed";rec["error"]=type(e).__name__
  if isinstance(e,urllib.error.HTTPError):rec["http_status"]=e.code
  checkpoint();raise
def ranges(keys):
 ss=sorted(keys);i=0
 while i<len(ss):
  j=i+1
  while j<len(ss) and ss[j]==ss[j-1]+3600:j+=1
  yield ss[i],ss[j-1]+3600,j-i;i=j
def filename(s,f):return raw/f"{s}-{f}.csv"
for s,f in itertools.product(SYMS,FAMS):
 filename(s,f).write_text("origin_epoch,close,quote_volume,trades\n" if f=="klines" else "origin_epoch,close\n")
receipts=[];gaps=[];support={};errors=[]
for r in pins:
 s,m,f=r["symbol"],r["month"],r["family"];stem=f"{s}-1h-{m}"
 try:
  url=f"{inventory.BASE}/{f}/{s}/1h/{stem}.zip";assert url==r["url"]
  b=fetch(url);h=hashlib.sha256(b).hexdigest()
  assert h==r["observed_sha256"] and len(b)==int(r["zip_bytes"])
  data=inventory.unpack(b,stem);assert len(data)==int(r["csv_bytes"])
  v,keys=inventory.validate_price(data,f,m)
  for field in ("schema","timestamp_unit","expected_rows","rows","usable_rows","missing_rows","invalid_rows","duplicate_rows","status"):
   assert str(v[field])==r[field],field
  lo,hi=inventory.bounds(m);grid=set(range(lo//1000+3600,hi//1000+1,3600))
  valid={k//1000 for k in keys};missing=grid-valid
  assert len(missing)==int(r["missing_rows"]) and valid<=grid
  support[s,m,f]=valid
  for a,z,n in ranges(missing):gaps.append((s,m,f,a,z,n))
  it=csv.reader(io.StringIO(data.decode("ascii")))
  if r["schema"]=="recognized_header":next(it)
  seen=set()
  with filename(s,f).open("a",newline="") as handle:
   w=csv.writer(handle,lineterminator="\n")
   for x in it:
    t=int(x[0])//1000+3600
    assert t in valid and t not in seen;seen.add(t)
    row=[t,canon(x[4])]
    if f=="klines":row.extend((canon(x[7]),int(x[8])))
    w.writerow(row)
  assert seen==valid
  receipts.append((s,m,f,len(grid),len(valid),len(missing),h))
 except Exception as e:
  errors.append((s,m,f,type(e).__name__,str(e)[:200]));break
write("receipts.csv",["symbol","month","family","expected_hours","usable_hours","missing_hours","source_sha256"],receipts)
write("unavailable-ranges.csv",["symbol","month","family","start_origin_epoch","end_exclusive_origin_epoch","hours"],gaps)
write("errors.csv",["symbol","month","family","type","error"],errors)
assert received<=720*1024*1024
if errors:
 (out/"gate.log").write_text(f"FAIL_FUTURES_RESTORE {len(journal)} requests zero fits\n");sys.exit(1)
assert len(journal)==len(receipts)==360 and sum(r[4] for r in receipts)==262488 and sum(r[5] for r in receipts)==600
intersections=[]
for s,m in itertools.product(SYMS,months):
 sets=[support[s,m,f] for f in FAMS];a=set.intersection(*sets)
 lo,hi=inventory.bounds(m);grid=set(range(lo//1000+3600,hi//1000+1,3600))
 # Independent complement-of-union reconstruction.
 b=grid-set.union(*(grid-v for v in sets));assert a==b
 p=parents[s,m];counts=[len(v) for v in sets]+[len(a)]
 assert counts==[int(p[k]) for k in ("trade_hours","mark_hours","index_hours","matched_hours")]
 intersections.append((s,m,*counts))
write("intersections.csv",["symbol","month","trade_hours","mark_hours","index_hours","matched_hours"],intersections)
assert sum(r[-1] for r in intersections)==87216
(out/"gate.log").write_text(f"PASS_FUTURES_RESTORE 360 262488 600 87216 360 {received} zero fits\n")
print((out/"gate.log").read_text().strip())
