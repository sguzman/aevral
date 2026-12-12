"""Independent C048 causal feature audit: direct slice sums and variance recursions."""
import collections,csv,hashlib,math,pathlib,sys
raw,panel,features,calibration,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
START=1577836800;TRAIN=1578441600;DEV=1704067200;END=1735689600
HS=(1,6,24,168);SYMS=('BTCUSDT','ETHUSDT');PARTS=('train','development')
names=[f'past_{v}_{h}' for h in HS for v in ('return','rv','negative_rv','jump')]
states=('ewma_short','ewma_long','garch_fast','garch_persistent')
keys=collections.defaultdict(list)
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']=='assessment' or r['horizon_hours']!='1':continue
  assert r['symbol'] in SYMS and r['partition'] in PARTS
  o=int(r['origin_epoch']);p=r['partition']
  assert (TRAIN<=o and o+3600<DEV) if p=='train' else (DEV<=o and o+3600<END)
  keys[r['symbol'],p].append((o,tuple((float(r[f'past_return_{h}']),float(r[f'past_rv_{h}'])) for h in HS)))
assert len(keys)==4
with calibration.open() as f:cal=list(csv.DictReader(f))
assert len(cal)==2 and [r['symbol'] for r in cal]==list(SYMS)
counts=collections.Counter();errors=collections.defaultdict(float);keyhash=hashlib.sha256();cals=[];total=0
def check(name,actual,expected,positive=False):
 a=float(actual);e=abs(a-expected)
 assert math.isfinite(a) and math.isfinite(expected) and (not positive or a>=0)
 assert e<=1e-10+1e-8*abs(expected),f'feature tolerance failed {name}'
 errors[name]=max(errors[name],e);counts[name]+=1
 return e
with features.open() as f:
 reader=csv.DictReader(f)
 assert reader.fieldnames==['symbol','partition','origin_epoch',*names,*states]
 for sym,c in zip(SYMS,cal):
  # Timestamp-keyed closes independently map to close-boundary epochs.
  close={}
  with (raw/(sym+'.csv')).open() as rf:
   for x in csv.DictReader(rf):
    t=int(x['open_epoch'])
    if t>=END:break
    v=float(x['close']);assert START<=t<END and (t-START)%300==0 and t+300 not in close and math.isfinite(v) and v>0
    close[t+300]=v
  ret={t:math.log(v/close[t-300]) for t,v in close.items() if t-300 in close}
  sq={t:v*v for t,v in ret.items()}
  neg={t:v*v if v<0 else 0. for t,v in ret.items()}
  bp={t:abs(v*ret[t-300]) for t,v in ret.items() if t-300 in ret}
  train_sq=[v for t,v in sq.items() if TRAIN<=t<DEV]
  n=len(train_sq);m=math.fsum(train_sq)/n
  assert int(c['n'])==n
  err=check('calibration',c['mean_sq_return'],m,True);cals.append((sym,n,err))
  d1=math.exp(-math.log(2)/12);d2=math.exp(-math.log(2)/288)
  for p in PARTS:
   rows=keys[sym,p];assert len(rows)==(32289 if p=='train' else 8783)
   assert all(a[0]<b[0] for a,b in zip(rows,rows[1:]))
   for o,old in rows:
    row=next(reader);assert (row['symbol'],row['partition'],int(row['origin_epoch']))==(sym,p,o)
    assert o%3600==0
    # All required prior return endpoints exist; direct window sums never cross left boundary.
    times=list(range(o-168*3600+300,o+1,300))
    history=[sq[t] for t in times];negative=[neg[t] for t in times]
    adjacent=[bp[t] for t in times[1:]]
    assert len(history)==2016
    for i,h in enumerate(HS):
     n=h*12;rv=math.fsum(history[-n:]);nr=math.fsum(negative[-n:])
     jump=max(rv-math.pi/2*math.fsum(adjacent[-(n-1):]),0.)
     ret_=math.log(close[o]/close[o-h*3600])
     for v,ref in zip(('return','rv','negative_rv','jump'),(ret_,rv,nr,jump)):
      check(v,row[f'past_{v}_{h}'],ref,v!='return')
     check('panel_return',old[i][0],ret_)
     check('panel_rv',old[i][1],rv,True)
    if p=='train':assert all(row[k]=='' for k in states)
    else:
     e1=e2=history[0]
     for q in history[1:]:e1=d1*e1+(1-d1)*q;e2=d2*e2+(1-d2)*q
     g1=g2=m
     for q in history:
      g1=(1-.10-.85)*m+.10*q+.85*g1
      g2=(1-.05-.94)*m+.05*q+.94*g2
     for k,v in zip(states,(e1,e2,g1,g2)):check(k,row[k],v,True)
    keyhash.update(f'{sym},{p},{o}\n'.encode('ascii'));total+=1
  del close,ret,sq,neg,bp,train_sq
 assert next(reader,None) is None
assert total==82144
assert all(counts[k]==total*4 for k in ('return','rv','negative_rv','jump','panel_return','panel_rv'))
assert all(counts[k]==2*8783 for k in states) and counts['calibration']==2
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
write('feature-audit.csv',['quantity','comparisons','max_abs_discrepancy'],[(k,counts[k],errors[k]) for k in sorted(counts)])
write('calibration-audit.csv',['symbol','n','max_abs_discrepancy'],cals)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
write('feature-fingerprints.csv',['artifact','sha256'],[('keys',keyhash.hexdigest()),('features',digest(features)),('calibration',digest(calibration))])
(out/'feature-gate.log').write_text(f'PASS_FEATURE_REPLAY {total} 16 4 2 zero assessment\n')
print((out/'feature-gate.log').read_text().strip())
