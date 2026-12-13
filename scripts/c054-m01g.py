"""C054 M01G: independent no-network gate for structurally valid incomplete archives."""
import csv,json,calendar,hashlib,pathlib,re,sys,itertools
root=pathlib.Path(sys.argv[1]);year=int(sys.argv[2]);out=pathlib.Path(sys.argv[3]);assert 2020<=year<=2024
def read(name):
 with (root/name).open(newline="") as f:return list(csv.DictReader(f))
for line in (root/"EVIDENCE.sha256").read_text().splitlines():
 h,p=line.split("  ",1);assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h
r=read("receipts.csv");q=read("requests.csv");i=read("intersections.csv")
budget=json.loads((root/"budget.json").read_text())
assert len(r)==72 and len(q)==144 and len(i)==24
assert budget["attempted"]==144 and budget["skipped"]==0 and not budget["access_stop"]
assert budget["received_bytes"]==sum(int(x["bytes"]) for x in q)<=72*(2097152+1024)
syms=("BTCUSDT","ETHUSDT");fams=("klines","markPriceKlines","indexPriceKlines")
months=[f"{year}-{m:02d}" for m in range(1,13)]
keys=list(itertools.product(syms,months,fams))
assert [(x["symbol"],x["month"],x["family"]) for x in r]==keys
with pathlib.Path("results/C054/m00/receipts.csv").open(newline="") as f:
 pins={x["url"]:x["observed_sha256"] for x in csv.DictReader(f) if x["family"] in fams and x["month"].startswith(str(year))}
assert len(pins)==(6 if year in (2020,2024) else 0)
n=missing=complete=0;by={}
for k,x,a,b in zip(keys,r,q[::2],q[1::2]):
 s,m,f=k;url=f"https://data.binance.vision/data/futures/um/monthly/{f}/{s}/1h/{s}-1h-{m}.zip"
 assert x["url"]==url and (a["url"],b["url"])==(url+".CHECKSUM",url)
 assert a["kind"]=="checksum" and b["kind"]=="zip"
 assert a["status"]==b["status"]=="ok" and a["http_status"]==b["http_status"]=="200"
 assert 0<int(a["bytes"])<=1024 and 0<int(b["bytes"])<=2097152 and int(x["zip_bytes"])==int(b["bytes"])
 assert x["published_sha256"]==x["observed_sha256"] and re.fullmatch("[0-9a-f]{64}",x["observed_sha256"])
 if url in pins:assert x["observed_sha256"]==pins[url]
 assert x["status"] in ("complete","gap") and x["timestamp_unit"]=="ms" and x["schema"] in ("positional","recognized_header")
 expected=calendar.monthrange(year,int(m[-2:]))[1]*24
 u=int(x["usable_rows"]);gap=int(x["missing_rows"])
 assert int(x["expected_rows"])==expected and int(x["rows"])==u and 0<u<=expected and gap==expected-u
 assert int(x["invalid_rows"])==int(x["duplicate_rows"])==0 and 0<int(x["csv_bytes"])<=8388608
 assert (x["status"]=="complete")== (gap==0)
 n+=u;missing+=gap;complete+=gap==0;by[k]=u
assert [(x["symbol"],x["month"]) for x in i]==list(itertools.product(syms,months))
matched=0
for x in i:
 s,m=x["symbol"],x["month"];ns=[by[s,m,f] for f in fams];h=calendar.monthrange(year,int(m[-2:]))[1]*24
 assert [int(x[k]) for k in ("trade_hours","mark_hours","index_hours")]==ns
 v=int(x["matched_hours"]);assert x["status"]=="verified_intersection" and max(0,sum(ns)-2*h)<=v<=min(ns)
 matched+=v
expected=sum(calendar.monthrange(year,m)[1]*48 for m in range(1,13))
assert n+missing==3*expected and matched>0
strict="PASS" if complete==72 else "FAIL"
assert (root/"gate.log").read_text().strip()==f"{strict}_PRICE_YEAR {year} {complete} 72 {matched} {expected} REQUESTS 144 zero fits"
assert (root/"audit.log").read_text().strip()==f"{strict}_PRICE_YEAR_REPLAY {year} {complete} 72 {n} {matched} {len(pins)} {len(pins)} REQUESTS 144 zero fits"
out.mkdir(parents=True,exist_ok=True)
gate=f"PASS_GAP_INVENTORY {year} 72 {complete} {n} {missing} {matched} {expected} zero fits"
(out/"gate.log").write_text(gate+"\n")
(out/"source-manifest.sha256").write_text(hashlib.sha256((root/"EVIDENCE.sha256").read_bytes()).hexdigest()+"\n")
print(gate)
