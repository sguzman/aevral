"""Independent C048 volatility scoring replay: scalar losses, direct index multiplicities."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np
panel,pred,scored,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
N=8784;B=10000;START=1704067200
syms=('BTCUSDT','ETHUSDT');hs=(1,6,24,168);targets=('rv',)
recipes=('persistence','champion','ewma_short','ewma_long','garch_fast','garch_persistent','ridge_own','ridge_cross','ridge_combined')
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def key(r):return (r['symbol'],int(r['horizon_hours']),r.get('target','rv'),r['recipe'])
actual={}
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']!='development':continue
  k=(r['symbol'],int(r['horizon_hours']),int(r['origin_epoch']))
  assert k not in actual;actual[k]=tuple(float(r['future_'+t]) for t in targets)
assert len(actual)==2*sum(N-h for h in hs)
metricrows=read(scored/'metrics.csv');metrics={key(r):r for r in metricrows}
introws=read(scored/'intervals.csv');intervals={(*key(r),int(r['block_hours'])):r for r in introws}
critrows=read(scored/'critical.csv');crit={int(r['block_hours']):r for r in critrows}
classrows=read(scored/'classification.csv');classes={key(r):r for r in classrows}
assert len(metricrows)==len(metrics)==72 and len(introws)==len(intervals)==168 and len(critrows)==len(crit)==3 and len(classrows)==len(classes)==56
errors=collections.defaultdict(float);checks=collections.Counter()
def close(name,v,ref):
 v=float(v);ref=float(ref);e=abs(v-ref)
 assert math.isfinite(v) and math.isfinite(ref) and e<=1e-10+1e-8*abs(ref),f'mismatch {name}'
 errors[name]=max(errors[name],e);checks[name]+=1
def loss(t,y,p):
 assert math.isfinite(y) and math.isfinite(p)
 if t=='return':return (p-y)**2
 if t=='rv':
  assert y>=0 and p>=1e-12
  return math.log(p)+y/p
 assert y>=0 and p>=0
 return (math.log1p(p)-math.log1p(y))**2
def sign(v):return (v>0)-(v<0)
keys=[];deltas=[];means=[];ns=[];signcounts=[];const=[];nread=0
with pred.open() as f:
 it=csv.DictReader(f)
 for s in syms:
  for h in hs:
   n=N-h
   for ti,t in enumerate(targets):
    vals=[[] for _ in recipes];err=[[] for _ in recipes];volerr=[[] for _ in recipes]
    for i in range(n):
     o=START+i*3600;y=actual[s,h,o][ti]
     for j,recipe in enumerate(recipes):
      r=next(it);assert key(r)==(s,h,t,recipe) and int(r['origin_epoch'])==o
      p=float(r['prediction']);vals[j].append(loss(t,y,p));err[j].append(p-y)
      volerr[j].append(math.sqrt(p)-math.sqrt(y));nread+=1
    for j,recipe in enumerate(recipes):
     r=metrics[s,h,t,recipe];e=err[j];assert int(r['n'])==n
     for name,v in [('mean_loss',math.fsum(vals[j])/n),('mae',math.fsum(map(abs,e))/n),('rmse',math.sqrt(math.fsum(x*x for x in e)/n)),('bias',math.fsum(e)/n)]:
      close('metric_'+name,v,r[name])
     v=volerr[j]
     for name,value in [('vol_mae',math.fsum(map(abs,v))/n),('vol_rmse',math.sqrt(math.fsum(x*x for x in v)/n)),('vol_bias',math.fsum(v)/n)]:close('metric_'+name,value,r[name])
    for j,recipe in enumerate(recipes[2:],2):
     d=[x-y for x,y in zip(vals[j],vals[1])]
     keys.append((s,h,t,recipe));means.append(math.fsum(d)/n);ns.append(n)
     signcounts.append((sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d)))
     const.append(all(v==d[0] for v in d))
     deltas.append(d+[0.]*(N-n))
 assert next(it,None) is None
assert nread==628866 and len(keys)==56
D=np.array(deltas,dtype=np.float64).T.copy();M=np.arange(N)[:,None]<np.array(ns)[None,:]
base=np.array(means);const=np.array(const);non=~const
upper=collections.defaultdict(list)
for L in (168,336,672):
 k=(N+L-1)//L
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(B,k),dtype=np.int64)
 dig=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()
 c=crit[L];assert c['starts_sha256']==dig
 boot=np.empty((B,56)); offsets=np.arange(L,dtype=np.int64)
 for a in range(0,B,64):
  z=starts[a:a+64];ix=((z[:,:,None]+offsets[None,None,:])%N).reshape(len(z),-1)[:,:N]
  weights=np.array([np.bincount(row,minlength=N) for row in ix],dtype=np.float64)
  assert np.all(weights.sum(axis=1)==N)
  sums=weights@D
  # Each task has one contiguous support prefix. Compute denominators from weights directly.
  den=np.column_stack([weights[:,:n].sum(axis=1) for n in sorted(set(ns))])
  den=den[:,[sorted(set(ns)).index(n) for n in ns]]
  with np.errstate(divide='ignore',invalid='ignore'):boot[a:a+len(z)]=np.where(den>0,sums/den,np.nan)
 valid=np.isfinite(boot).sum(axis=0);assert np.all(valid>=9500)
 boot[:,const]=base[const];sd=np.nanstd(boot,axis=0,ddof=1);sd[const]=0
 assert np.all(sd[non]>0)
 joint=np.isfinite(boot[:,non]).all(axis=1);assert joint.sum()>=9500
 z=np.sort(np.max(np.abs((boot[joint][:,non]-base[non])/sd[non]),axis=1))
 cv=float(z[math.ceil(.95*(len(z)-1))])
 assert int(c['joint_valid_draws'])==joint.sum() and int(c['nonconstant'])==non.sum() and int(c['constant'])==const.sum()
 close('critical_value',cv,c['critical_value'])
 for i,key_ in enumerate(keys):
  r=intervals[(*key_,L)]
  assert r['primary']==str(L==336) and int(r['n'])==ns[i] and int(r['valid_draws'])==valid[i]
  assert r['status']==('constant' if const[i] else 'resolved')
  assert tuple(int(r[v]) for v in ('wins','ties','losses'))==signcounts[i]
  lo,hi=base[i]-cv*sd[i],base[i]+cv*sd[i]
  nominal=np.nanquantile(boot[:,i],[.025,.975])
  for name,v in [('delta',base[i]),('bootstrap_sd',sd[i]),('nominal_lo',nominal[0]),('nominal_hi',nominal[1]),('adjusted_lo',lo),('adjusted_hi',hi)]:close('interval_'+name,v,r[name])
  upper[key_].append(hi)
for i,k in enumerate(keys):
 r=classes[k];close('classification_delta',base[i],r['delta'])
 status='robust' if base[i]<0 and max(upper[k])<0 else 'suggestive' if base[i]<0 else 'no_observed_improvement'
 assert r['classification']==status
with (out/'replay.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['quantity','comparisons','max_abs_discrepancy'])
 for k in sorted(checks):w.writerow([k,checks[k],errors[k]])
(out/'gate.log').write_text('PASS_VOL_SCORE_REPLAY 72 56 168 30000 zero assessment\n')
print((out/'gate.log').read_text().strip())
