"""Independent direct-window audit; emit aggregate errors and hashes only."""
import bisect,collections,csv,datetime as dt,hashlib,math,pathlib,sys
raw=pathlib.Path(sys.argv[1]);panel=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def stamp(d):return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())
start,end=stamp('2020-01-01'),stamp('2026-12-01')
parts=[('train','2020-01-08','2024-01-01','2024-01-01'),('development','2024-01-01','2025-01-01','2025-01-01'),('assessment','2025-01-01','2026-11-24','2026-12-01')]
hs=(1,6,24,168)
with open('results/C046/m01r/support.csv') as f:locked={(r['symbol'],r['partition'],int(r['horizon_hours'])):int(r['eligible_origins']) for r in csv.DictReader(f) if r['symbol']!='joint'}
assert len(locked)==24 and sum(locked.values())==455392
counts=collections.Counter();maxerr=collections.defaultdict(float);checks=collections.Counter();keyhash=hashlib.sha256();total=0
with panel.open() as f:
 reader=csv.DictReader(f)
 header=['symbol','partition','horizon_hours','origin_epoch','hour_utc','weekday_utc']+[f'past_{v}_{h}' for h in hs for v in ('return','rv','quote','trades')]+['future_return','future_rv','future_quote','future_trades']
 assert reader.fieldnames==header
 for sym in ('BTCUSDT','ETHUSDT'):
  bars={}
  with (raw/(sym+'.csv')).open() as rf:
   for row in csv.DictReader(rf):
    t=int(row['open_epoch']);c=float(row['close']);v=float(row['quote_volume']);n=int(row['trades'])
    assert start<=t<end and (t-start)%300==0 and t not in bars and math.isfinite(c) and c>0 and math.isfinite(v) and v>=0 and n>=0
    bars[t]=(c,v,n)
  missing=[t for t in range(start,end,300) if t not in bars]
  assert len(missing)==470
  hourly={}
  for a in range(start,end,3600):
   times=range(a-300,a+3600,300)
   if not all(t in bars for t in times):continue
   values=[bars[t] for t in times]
   hourly[a]=(math.fsum(math.log(values[i][0]/values[i-1][0])**2 for i in range(1,13)),math.fsum(v[1] for v in values[1:]),sum(v[2] for v in values[1:]))
  def stats(a,b):
   x=[hourly[t] for t in range(a,b,3600)]
   return (math.log(bars[b-300][0]/bars[a-300][0]),math.fsum(t[0] for t in x),math.fsum(t[1] for t in x),sum(t[2] for t in x))
  def check(row,names,ref):
   for i,(name,expected) in enumerate(zip(names,ref)):
    kind=('return','rv','quote','trades')[i]
    if i==3:
     actual=int(row[name]);assert actual==expected;err=0
    else:
     actual=float(row[name]);assert math.isfinite(actual) and (i==0 or actual>=0)
     err=abs(actual-expected)
     tol=(1e-12,1e-10+1e-9*abs(expected),0.1+1e-9*abs(expected))[i]
     if err>tol:raise AssertionError(f'numerical tolerance exceeded: {name}; no values emitted')
    maxerr[kind]=max(maxerr[kind],err);checks[kind]+=1
  for part,first,last,cutoff in parts:
   for h in hs:
    for o in range(stamp(first),stamp(last),3600):
     a=o-168*3600-300;b=o+h*3600
     if a<start or b>end or b>=stamp(cutoff):continue
     if bisect.bisect_left(missing,a)!=bisect.bisect_left(missing,b):continue
     row=next(reader);key=(sym,part,h,o)
     assert (row['symbol'],row['partition'],int(row['horizon_hours']),int(row['origin_epoch']))==key
     d=dt.datetime.fromtimestamp(o,dt.timezone.utc)
     assert int(row['hour_utc'])==d.hour and int(row['weekday_utc'])==d.weekday()
     for k in hs:check(row,[f'past_{v}_{k}' for v in ('return','rv','quote','trades')],stats(o-k*3600,o))
     check(row,['future_return','future_rv','future_quote','future_trades'],stats(o,b))
     keyhash.update((','.join(map(str,key))+'\n').encode('ascii'))
     counts[sym,part,h]+=1;total+=1
  del bars,hourly
 assert next(reader,None) is None
assert dict(counts)==locked and total==455392
assert all(checks[k]==total*5 for k in ('return','rv','quote','trades'))
with (out/'support.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['symbol','partition','horizon_hours','eligible_rows'])
 for k,n in sorted(counts.items()):w.writerow([*k,n])
with (out/'numerical-audit.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['quantity','comparisons','max_abs_discrepancy'])
 for k in ('return','rv','quote','trades'):w.writerow([k,checks[k],maxerr[k]])
with panel.open('rb') as f:panelsha=hashlib.file_digest(f,'sha256').hexdigest()
(out/'fingerprints.csv').write_text('artifact,sha256\nkeys,'+keyhash.hexdigest()+'\npanel,'+panelsha+'\n')
(out/'gate.log').write_text(f'PASS_PANEL {total} {len(counts)} 18 4 {sum(checks.values())} zero fits\n')
print((out/'gate.log').read_text().strip())
