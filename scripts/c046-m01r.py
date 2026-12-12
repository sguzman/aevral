"""C046 M01R: pinned incomplete-archive recovery, gap masks and support only."""
import bisect,collections,csv,datetime as dt,decimal,hashlib,io,itertools,pathlib,sys,time,urllib.request,zipfile
from decimal import Decimal as D
decimal.getcontext().prec=60
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def write(name,head,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(head);w.writerows(rows)
def ts(d):return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
def bounds(m):
 a=dt.date.fromisoformat(m+'-01');b=a.replace(year=a.year+1,month=1) if a.month==12 else a.replace(month=a.month+1)
 return ts(str(a)),ts(str(b))
def canon(x):
 return (format(x.normalize(),'f') if x else '0') if isinstance(x,D) else str(x)
def digest(rows):
 h=hashlib.sha256()
 for r in rows:h.update((','.join(map(canon,r))+'\n').encode('ascii'))
 return h.hexdigest()
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect)
last=None;requests=0;bytes_total=0
def fetch(url):
 global last,requests,bytes_total
 if last is not None:time.sleep(max(0,1-(time.monotonic()-last)))
 last=time.monotonic();requests+=1;assert requests<=26
 with opener.open(urllib.request.Request(url,headers={'User-Agent':'Aevral-public-research/0.1'}),timeout=15) as f:
  assert f.status==200
  b=f.read(2*1024*1024+1)
  assert len(b)<=2*1024*1024;bytes_total+=len(b);return b
allr=[r for y in range(2020,2027) for r in read(f'results/C046/m01/{y}/receipts.csv')]
assert len(allr)==166 and len({(r['symbol'],r['month']) for r in allr})==166
assert all(r['published_sha256']==r['observed_sha256'] and len(r['observed_sha256'])==64 for r in allr)
bad=[r for r in allr if r['status']!='passed'];assert len(bad)==26 and all(r['error']=='ValueError: coverage or row validation failed' for r in bad)
assert sum(int(r['expected_rows']) for r in allr)==1454976
receipts=[];ranges=[];reasons=[];errors=[];unavailable=collections.defaultdict(set)
for r in allr:
 sym,m=r['symbol'],r['month'];lo,hi=bounds(m);grid=set(range(lo,hi,300));n=len(grid)
 assert n==int(r['expected_rows'])
 if r['status']=='passed':
  assert int(r['rows'])==n and int(r['hourly_rows'])==n//12 and r['hourly_sha256']==r['independent_sha256']
  receipts.append((sym,m,'reused_complete',n,n,0,0,0,n//12,r['hourly_sha256'],r['observed_sha256']))
  continue
 try:
  b=fetch(r['url']);h=hashlib.sha256(b).hexdigest();assert h==r['observed_sha256'] and len(b)==int(r['zip_bytes'])
  name=f'{sym}-5m-{m}.csv'
  with zipfile.ZipFile(io.BytesIO(b)) as z:
   ms=z.infolist();assert len(ms)==1 and ms[0].filename==name and ms[0].file_size<=8*1024*1024
   data=z.read(ms[0]);assert len(data)==int(r['csv_bytes'])
  unit=1000000 if m>='2025-01' else 1000
  slots=collections.defaultdict(list);issues=collections.Counter();quarantine=set();unmapped=0;prev=None;rows=0
  for x in csv.reader(io.StringIO(data.decode('ascii'))):
   rows+=1
   try:
    t=int(x[0]);assert t%unit==0 and t//unit in grid
   except (ValueError,IndexError,AssertionError):
    unmapped+=1;issues['unmapped_timestamp']+=1;continue
   k=t//unit;slots[k].append(None)
   if len(slots[k])>1:quarantine.add(k);issues['duplicate_row']+=1
   if prev is not None and k<=prev:quarantine.add(k);issues['nonincreasing_row']+=1
   prev=k
   try:
    assert len(x)==12
   except AssertionError:quarantine.add(k);issues['column_count']+=1;continue
   try:
    assert int(x[6])==t+300*unit-1
   except (ValueError,AssertionError):quarantine.add(k);issues['close_timestamp']+=1;continue
   try:
    op,high,low,c,v,q,tb,tq=map(D,[x[1],x[2],x[3],x[4],x[5],x[7],x[9],x[10]])
    trades=int(x[8])
    assert all(y.is_finite() for y in (op,high,low,c,v,q,tb,tq))
    assert 0<low<=min(op,c)<=max(op,c)<=high and 0<=tb<=v and 0<=tq<=q and trades>=0
    slots[k][-1]=(k,op,high,low,c,v,q,trades,tb,tq)
   except (ValueError,decimal.InvalidOperation,AssertionError):quarantine.add(k);issues['invalid_ohlcv']+=1
  assert rows==int(r['rows']) and sum(map(len,slots.values()))+unmapped==rows
  absent=grid-set(slots);valid={k:v[0] for k,v in slots.items() if k not in quarantine}
  assert all(v is not None for v in valid.values())
  assert len(absent)+len(quarantine)+len(valid)==n and not (absent&quarantine or absent&valid.keys() or quarantine&valid.keys())
  unavailable[sym].update(absent|quarantine)
  for label,ks in [('absent',absent),('quarantined',quarantine)]:
   ss=sorted(ks);i=0
   while i<len(ss):
    j=i+1
    while j<len(ss) and ss[j]==ss[j-1]+300:j+=1
    ranges.append((sym,m,label,ss[i],ss[j-1]+300,j-i));i=j
  for label,count in sorted(issues.items()):reasons.append((sym,m,label,count))
  def agg(t,rs):
   return (t,rs[0][1],max(x[2] for x in rs),min(x[3] for x in rs),rs[-1][4],*(sum(x[i] for x in rs) for i in range(5,10)))
  a=[agg(t,[valid[k] for k in range(t,t+3600,300)]) for t in range(lo,hi,3600) if all(k in valid for k in range(t,t+3600,300))]
  groups=collections.defaultdict(list)
  for k,v in sorted(valid.items()):groups[k//3600*3600].append(v)
  z=[]
  for t,g in sorted(groups.items()):
   if len(g)!=12:continue
   assert [x[0] for x in g]==list(range(t,t+3600,300))
   cols=list(zip(*g));z.append((t,cols[1][0],max(cols[2]),min(cols[3]),cols[4][-1],*(sum(c) for c in cols[5:])))
  assert a==z and digest(a)==digest(z)
  receipts.append((sym,m,'recovered_gap_aware',n,len(valid),len(absent),len(quarantine),unmapped,len(a),digest(a),h))
 except Exception as e:errors.append((sym,m,type(e).__name__,str(e)[:300]))
write('receipts.csv',['symbol','month','status','expected_slots','usable_slots','absent_slots','quarantined_slots','unmapped_rows','complete_hours','hourly_sha256','source_sha256'],receipts)
write('unavailable-ranges.csv',['symbol','month','status','start_utc_epoch','end_exclusive_utc_epoch','slots'],ranges)
write('reason-counts.csv',['symbol','month','reason','rows'],reasons)
write('errors.csv',['symbol','month','type','error'],errors)
assert requests<=26 and bytes_total<=52*1024*1024
if errors:
 (out/'gate.log').write_text(f'FAIL {len(errors)} archive failures {requests} requests zero fits\n')
 sys.exit(0)
assert requests==26 and len(receipts)==166
# Reconstruct masks independently from persisted ranges, not original in-memory sets.
replayed=collections.defaultdict(set)
for sym,m,label,a,b,n in ranges:
 ks=set(range(a,b,300));assert len(ks)==n and not (ks&replayed[sym]);replayed[sym].update(ks)
assert dict(replayed)==dict(unavailable)
start,end=ts('2020-01-01'),ts('2026-12-01')
partitions=[('train','2020-01-08','2024-01-01','2024-01-01'),('development','2024-01-01','2025-01-01','2025-01-01'),('assessment','2025-01-01','2026-11-24','2026-12-01')]
support=[]
for sym in ['BTCUSDT','ETHUSDT','joint']:
 badset=unavailable['BTCUSDT']|unavailable['ETHUSDT'] if sym=='joint' else unavailable[sym]
 ordered=sorted(badset)
 # independent prefix-count mask over the entire fixed UTC lattice
 prefix=[0]
 for t in range(start,end,300):prefix.append(prefix[-1]+(t in badset))
 for part,first,last,cutoff in partitions:
  for h in (1,6,24,168):
   total=eligible=gap=boundary=0
   for o in range(ts(first),ts(last),3600):
    total+=1;a=o-168*3600-300;b=o+h*3600
    if a<start or b>end or b>=ts(cutoff):boundary+=1;continue
    x=bisect.bisect_left(ordered,a);y=bisect.bisect_left(ordered,b)
    count=prefix[(b-start)//300]-prefix[(a-start)//300]
    assert count==y-x
    if count:gap+=1
    else:eligible+=1
   assert total==eligible+gap+boundary
   support.append((sym,part,h,total,eligible,gap,boundary))
write('support.csv',['symbol','partition','horizon_hours','candidate_origins','eligible_origins','gap_excluded','boundary_excluded'],support)
expected=sum(r[3] for r in receipts);usable=sum(r[4] for r in receipts);absent=sum(r[5] for r in receipts);quarantined=sum(r[6] for r in receipts)
assert expected==usable+absent+quarantined==1454976
(out/'gate.log').write_text(f'PASS_GAP_AWARE 166 26 {expected} {usable} {absent} {quarantined} {len(support)} {requests} zero fits\n')
print((out/'gate.log').read_text().strip())
