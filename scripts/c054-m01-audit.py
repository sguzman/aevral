"""Independent C054 M01 annual aggregate receipt audit; no network or raw data."""
import calendar,collections,csv,itertools,json,pathlib,re,sys
year=int(sys.argv[1]);root=pathlib.Path(sys.argv[2]);assert 2020<=year<=2024
SYMS=("BTCUSDT","ETHUSDT");FAMS=("klines","markPriceKlines","indexPriceKlines")
months=[f"{year}-{m:02d}" for m in range(1,13)]
expected={(s,m,f):f"https://data.binance.vision/data/futures/um/monthly/{f}/{s}/1h/{s}-1h-{m}.zip" for s,m,f in itertools.product(SYMS,months,FAMS)}
hours={m:calendar.monthrange(year,int(m[-2:]))[1]*24 for m in months}
def load(p):
 with p.open(newline="") as f:return list(csv.DictReader(f))
r=load(root/"receipts.csv");requests=load(root/"requests.csv");intersections=load(root/"intersections.csv");lanes=load(root/"lanes.csv")
budget=json.loads((root/"budget.json").read_text());journal=json.loads((root/"journal.json").read_text())
assert len(r)==72 and len(requests)==144 and len(intersections)==24
assert [(v["symbol"],v["month"],v["family"]) for v in r]==list(expected)
prior={v["url"]:v["observed_sha256"] for v in load(pathlib.Path("results/C054/m00/receipts.csv")) if v["family"] in FAMS and v["month"].startswith(str(year))}
assert len(prior)==(6 if year in (2020,2024) else 0)
by_key={};complete=0;usable=0;blocked=False;pinned_ok=0
for i,v in enumerate(r):
 k=v["symbol"],v["month"],v["family"];u=expected[k];assert v["url"]==u
 a,b=requests[2*i:2*i+2];assert (a["url"],a["kind"],b["url"],b["kind"])==(u+".CHECKSUM","checksum",u,"zip")
 for req,cap in ((a,1024),(b,2097152)):
  assert 0<=int(req["bytes"])<=cap
  if blocked:assert req["status"]=="skipped"
  if req["http_status"] in ("401","403","418","429","451"):
   assert req["status"]=="access_denied";blocked=True
  if req["status"]=="ok":assert req["http_status"]=="200"
  if req["status"]=="skipped":assert int(req["bytes"])==0 and req["http_status"]==""
 if a["status"]!="ok":assert b["status"]=="skipped"
 if b["status"]=="ok":
  assert a["status"]=="ok" and re.fullmatch("[0-9a-f]{64}",v["published_sha256"]) and re.fullmatch("[0-9a-f]{64}",v["observed_sha256"])
  assert int(v["zip_bytes"])==int(b["bytes"])
 if v["status"] in ("complete","gap","invalid"):
  assert v["published_sha256"]==v["observed_sha256"] and b["status"]=="ok"
  assert v["timestamp_unit"]=="ms" and v["schema"] in ("positional","recognized_header")
  assert int(v["expected_rows"])==hours[k[1]]
  n=int(v["usable_rows"]);assert 0<=n<=hours[k[1]]
  assert int(v["missing_rows"])==hours[k[1]]-n
  assert int(v["rows"])==n+int(v["invalid_rows"])
  assert 0<=int(v["duplicate_rows"])<=int(v["invalid_rows"])
  assert 0<=int(v["csv_bytes"])<=8388608
  usable+=n
  if v["status"]=="complete":
   assert n==hours[k[1]] and int(v["invalid_rows"])==int(v["duplicate_rows"])==0
   complete+=1
  elif v["status"]=="gap":assert n<hours[k[1]] and int(v["invalid_rows"])==0
  else:assert int(v["invalid_rows"])>0
  if u in prior:assert v["observed_sha256"]==prior[u];pinned_ok+=1
 by_key[k]=v
assert len({v["url"] for v in requests})==144
attempted=sum(v["status"]!="skipped" for v in requests)
received=sum(int(v["bytes"]) for v in requests)
assert budget==dict(attempted=attempted,skipped=144-attempted,received_bytes=received,access_stop=blocked)
assert received<=72*(2097152+1024)
assert journal["year"]==year and journal["received_bytes"]==received and journal["access_stop"]==blocked
assert len(journal["requests"])==144
for a,b in zip(requests,journal["requests"]):
 assert a=={k:str(v) for k,v in b.items()}
assert [(v["symbol"],v["month"]) for v in intersections]==list(itertools.product(SYMS,months))
matched=0
for v in intersections:
 s,m=v["symbol"],v["month"];rs=[by_key[s,m,f] for f in FAMS]
 vals=[v[k] for k in ("trade_hours","mark_hours","index_hours")]
 assert vals==[r["usable_rows"] for r in rs]
 if all(x!="" for x in vals):
  n=int(v["matched_hours"]);ns=list(map(int,vals))
  assert max(0,sum(ns)-2*hours[m])<=n<=min(ns)
  assert v["status"]=="verified_intersection";matched+=n
 else:assert v["matched_hours"]=="" and v["status"]=="unavailable"
counts=collections.Counter((v["family"],v["status"]) for v in r)
assert len(lanes)==len(counts) and {(v["family"],v["status"]):int(v["count"]) for v in lanes}==counts
expected_hours=2*sum(hours.values())
passed=complete==72 and matched==expected_hours and pinned_ok==len(prior) and not blocked and attempted==144
primary=f"{'PASS_PRICE_YEAR' if passed else 'FAIL_PRICE_YEAR'} {year} {complete} 72 {matched} {expected_hours} REQUESTS {attempted} zero fits"
assert (root/"gate.log").read_text().strip()==primary
gate=f"{'PASS_PRICE_YEAR_REPLAY' if passed else 'FAIL_PRICE_YEAR_REPLAY'} {year} {complete} 72 {usable} {matched} {pinned_ok} {len(prior)} REQUESTS {attempted} zero fits"
(root/"audit.log").write_text(gate+"\n");print(gate)
