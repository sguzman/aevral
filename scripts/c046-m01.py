"""C046 M01: verify monthly candles and persist only receipts/fingerprints."""
import collections,csv,datetime as dt,decimal,hashlib,io,itertools,pathlib,re,sys,time,urllib.request,zipfile
from decimal import Decimal as D
decimal.getcontext().prec=60
BASE="https://data.binance.vision/data/spot/monthly/klines"
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
last=None
requests=0
def fetch(url,cap):
 global last,requests
 if last is not None:time.sleep(max(0,1-(time.monotonic()-last)))
 last=time.monotonic();requests+=1
 assert requests<=48
 req=urllib.request.Request(url,headers={"User-Agent":"Aevral-public-research/0.1"})
 with opener.open(req,timeout=15) as r:
  if r.status!=200:raise ValueError("HTTP status")
  b=r.read(cap+1)
  if len(b)>cap:raise ValueError("response cap exceeded")
  return b
def bounds(month):
 a=dt.datetime.fromisoformat(month+"-01").replace(tzinfo=dt.timezone.utc)
 b=a.replace(year=a.year+1,month=1) if a.month==12 else a.replace(month=a.month+1)
 return int(a.timestamp()),int(b.timestamp())
def canon(x):
 if isinstance(x,D):return format(x.normalize(),'f') if x else '0'
 return str(x)
def digest(rows):
 h=hashlib.sha256()
 for r in rows:h.update((','.join(map(canon,r))+'\n').encode('ascii'))
 return h.hexdigest()
def aggregate(rs):
 # t, open, high, low, close, base volume, quote volume, count, taker base, taker quote
 assert len(rs)==12 and all(r[0]==rs[0][0]+300*i for i,r in enumerate(rs))
 return (rs[0][0],rs[0][1],max(r[2] for r in rs),min(r[3] for r in rs),rs[-1][4],*(sum(r[i] for r in rs) for i in range(5,10)))
def replay(rs):
 groups=collections.defaultdict(list)
 for r in rs:groups[r[0]//3600*3600].append(r)
 out=[]
 for t,g in sorted(groups.items()):
  assert [r[0] for r in g]==list(range(t,t+3600,300))
  cols=list(zip(*g))
  out.append((t,cols[1][0],max(cols[2]),min(cols[3]),cols[4][-1],*(sum(col) for col in cols[5:])))
 return out
year=int(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
assert 2020<=year<=2026
with open('results/C046/m00/receipts.csv',newline='') as f:
 pinned={(r['symbol'],r['month']):r['observed_sha256'] for r in csv.DictReader(f) if r['interval']=='5m' and r['status']=='passed'}
assert len(pinned)==6
months=[f'{year}-{m:02d}' for m in range(1,12 if year==2026 else 13)]
fields=['symbol','month','url','published_sha256','observed_sha256','zip_bytes','csv_bytes','timestamp_unit','expected_rows','rows','missing_rows','invalid_rows','hourly_rows','hourly_sha256','independent_sha256','status','error']
passed=total=total_hours=total_bytes=0
with (out/'receipts.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
 for symbol,month in itertools.product(('BTCUSDT','ETHUSDT'),months):
  name=f'{symbol}-5m-{month}';url=f'{BASE}/{symbol}/5m/{name}.zip'
  lo,hi=bounds(month);unit=1000000 if month>='2025-01' else 1000;expected=(hi-lo)//300
  r=dict(symbol=symbol,month=month,url=url,timestamp_unit='us' if unit==1000000 else 'ms',expected_rows=expected,status='failed')
  try:
   parts=fetch(url+'.CHECKSUM',1024).decode('ascii').strip().split()
   if len(parts)!=2 or not re.fullmatch('[0-9a-fA-F]{64}',parts[0]) or parts[1].lstrip('*')!=name+'.zip':raise ValueError('unexpected checksum')
   r['published_sha256']=parts[0].lower()
   b=fetch(url,2*1024*1024);r['zip_bytes']=len(b);total_bytes+=len(b)
   h=hashlib.sha256(b).hexdigest();r['observed_sha256']=h
   if h!=r['published_sha256'] or ((symbol,month) in pinned and h!=pinned[symbol,month]):raise ValueError('checksum mismatch or source revision')
   with zipfile.ZipFile(io.BytesIO(b)) as z:
    ms=z.infolist()
    if len(ms)!=1 or ms[0].filename!=name+'.csv' or ms[0].file_size>8*1024*1024:raise ValueError('ZIP member or size')
    data=z.read(ms[0]);r['csv_bytes']=len(data)
   rows=invalid=0;seen=set();prev=None;parsed=[]
   for x in csv.reader(io.StringIO(data.decode('ascii'))):
    rows+=1
    try:
     if len(x)!=12:raise ValueError('column count')
     t,end=int(x[0]),int(x[6]);step=300*unit
     if not lo*unit<=t<hi*unit or (t-lo*unit)%step or end!=t+step-1 or t in seen or (prev is not None and t<=prev):raise ValueError('timestamp')
     prev=t;seen.add(t)
     op,h,l,c,v,q,tb,tq=map(D,[x[1],x[2],x[3],x[4],x[5],x[7],x[9],x[10]])
     n=int(x[8])
     if not all(y.is_finite() for y in (op,h,l,c,v,q,tb,tq)) or not 0<l<=min(op,c)<=max(op,c)<=h or not 0<=tb<=v or not 0<=tq<=q or n<0:raise ValueError('invalid OHLCV')
     parsed.append((t//unit,op,h,l,c,v,q,n,tb,tq))
    except (ValueError,decimal.InvalidOperation,OverflowError):invalid+=1
   r.update(rows=rows,missing_rows=expected-len(seen),invalid_rows=invalid)
   if rows!=expected or len(seen)!=expected or invalid:raise ValueError('coverage or row validation failed')
   hourly=[aggregate(parsed[i:i+12]) for i in range(0,len(parsed),12)]
   a,b=digest(hourly),digest(replay(parsed))
   r.update(hourly_rows=len(hourly),hourly_sha256=a,independent_sha256=b)
   if len(hourly)!=(hi-lo)//3600 or a!=b:raise ValueError('hourly aggregation mismatch')
   r['status']='passed';passed+=1;total+=rows;total_hours+=len(hourly)
  except Exception as e:r['error']=f'{type(e).__name__}: {e}'[:500]
  w.writerow(r);f.flush()
n=2*len(months)
assert requests<=2*n and total_bytes<=n*2*1024*1024
(out/'gate.log').write_text(f'{"PASS" if passed==n else "FAIL"} {year} {passed} {n} {total} {total_hours} {requests} {total_bytes} zero fits\n')
print((out/'gate.log').read_text().strip())
