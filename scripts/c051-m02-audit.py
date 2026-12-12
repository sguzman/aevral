"""C051 independent scalar Cholesky covariance loss and direct-index bootstrap audit."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np
targets,pred,scored,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
N=8784;DRAWS=10000;START=1704067200
hs=(1,6,24,168)
recipes=("static_cov","persistence_cov","multiscale_cov","static_corr_strong","persistence_corr_strong","multiscale_corr_strong","shrink_corr_strong","factor_multiscale","ridge_corr_strong","ridge_lag_corr_strong")
assert np.__version__=="2.3.5"
def key(r):return int(r['horizon_hours']),r['recipe']
def load(name,keyfn,n):
 with (scored/name).open() as f:rows=list(csv.DictReader(f))
 d={keyfn(r):r for r in rows};assert len(rows)==len(d)==n
 return d
metrics=load('metrics.csv',key,40)
attribution=load('attribution.csv',lambda r:(int(r['horizon_hours']),r['candidate'],r['reference']),24)
intervals=load('intervals.csv',lambda r:(*key(r),int(r['block_hours'])),108)
crit=load('critical.csv',lambda r:int(r['block_hours']),3)
classes=load('classification.csv',key,36)
errors=collections.defaultdict(float);checks=collections.Counter()
def close(name,v,ref):
 v=float(v);ref=float(ref);e=abs(v-ref)
 assert math.isfinite(v) and math.isfinite(ref) and e<=1e-10+1e-8*abs(ref),f'mismatch {name}: {v} vs {ref}'
 errors[name]=max(errors[name],e);checks[name]+=1
def mean(a):return math.fsum(a)/len(a)
def observed(v):
 a,b,c=v;assert all(map(math.isfinite,v)) and a>=0 and b>=0
 den=math.sqrt(a*b);assert abs(c)<=den+1e-10+1e-8*den
def loss(v,s):
 A,B,C=v;a,b,c=s
 assert all(map(math.isfinite,v)) and A>0 and B>0 and A*B-C*C>0
 # Cholesky F=L L^T; solve F x=S[:,j] by two triangular substitutions.
 l11=math.sqrt(A);l21=C/l11;l22=math.sqrt(B-l21*l21)
 assert l22>0
 def solve(u,w):
  z1=u/l11;z2=(w-l21*z1)/l22
  x2=z2/l22;x1=(z1-l21*x2)/l11
  return x1,x2
 trace=solve(a,c)[0]+solve(c,b)[1]
 result=2*(math.log(l11)+math.log(l22))+trace
 assert math.isfinite(result);return result
def err(v):
 return mean(list(map(abs,v))),math.sqrt(mean([x*x for x in v])),mean(v)
actual={}
with targets.open() as f:
 it=csv.DictReader(f)
 assert it.fieldnames==['partition','horizon_hours','origin_epoch','future_a','future_b','future_c']
 for r in it:
  if r['partition']=='train':continue
  assert r['partition']=='development'
  h,o=int(r['horizon_hours']),int(r['origin_epoch'])
  assert h in hs and (h,o) not in actual and START<=o<START+(N-h)*3600 and o%3600==0
  s=tuple(float(r['future_'+v]) for v in 'abc');observed(s);actual[h,o]=s
assert len(actual)==34937
keys=[];deltas=[];means=[];ns=[];signcounts=[];const=[];nread=0
with pred.open() as f:
 it=csv.DictReader(f)
 assert it.fieldnames==['horizon_hours','origin_epoch','recipe','a','b','c']
 for h in hs:
  n=N-h
  losses=[[] for _ in recipes];ce=[[] for _ in recipes];re=[[] for _ in recipes]
  ea=[[] for _ in recipes];eb=[[] for _ in recipes];qa=[[] for _ in recipes];qb=[[] for _ in recipes]
  nc=0
  for i in range(n):
   o=START+i*3600;s=actual[h,o];a,b,c=s
   valid=a>0 and b>0;nc+=valid
   if valid:rc=max(-1.,min(1.,c/math.sqrt(a*b)))
   margin=None
   for j,recipe in enumerate(recipes):
    r=next(it);assert key(r)==(h,recipe) and int(r['origin_epoch'])==o
    v=tuple(float(r[k]) for k in 'abc');A,B,C=v
    if j==3:margin=(A,B)
    if j in (4,5,6,8,9):assert (A,B)==margin
    losses[j].append(loss(v,s));ce[j].append(C-c)
    if valid:re[j].append(C/math.sqrt(A*B)-rc)
    ea[j].append(A-a);eb[j].append(B-b)
    qa[j].append(math.log(A)+a/A);qb[j].append(math.log(B)+b/B)
    nread+=1
  for j,recipe in enumerate(recipes):
   r=metrics[h,recipe];assert int(r['n'])==n and int(r['correlation_n'])==nc and int(r['correlation_excluded'])==n-nc
   close('mean_matrix_loss',mean(losses[j]),r['mean_matrix_loss'])
   for name,v in zip(('mae','rmse','bias'),err(ce[j])):close('covariance_'+name,v,r['covariance_'+name])
   if nc:
    assert len(re[j])==nc
    for name,v in zip(('mae','rmse','bias'),err(re[j])):close('correlation_'+name,v,r['correlation_'+name])
   else:assert all(r['correlation_'+v]=='' for v in ('mae','rmse','bias'))
   for sym,e,q in (('btc',ea[j],qa[j]),('eth',eb[j],qb[j])):
    close(sym+'_qlike',mean(q),r[sym+'_qlike'])
    for name,v in zip(('mae','rmse'),err(e)[:2]):close(sym+'_'+name,v,r[sym+'_'+name])
  for j,k in ((4,3),(5,3),(6,3),(8,3),(9,3),(9,8)):
   r=attribution[h,recipes[j],recipes[k]];assert int(r['n'])==n
   close('attribution_delta',mean([x-y for x,y in zip(losses[j],losses[k])]),r['mean_matrix_loss_delta'])
  for j,recipe in enumerate(recipes):
   if j==3:continue
   d=[x-y for x,y in zip(losses[j],losses[3])]
   keys.append((h,recipe));means.append(mean(d));ns.append(n)
   signcounts.append((sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d)))
   const.append(all(v==d[0] for v in d));deltas.append(d+[0.]*(N-n))
 assert next(it,None) is None
assert nread==349370 and len(keys)==36
D=np.array(deltas,dtype=np.float64).T.copy();base=np.array(means);const=np.array(const);non=~const
upper=collections.defaultdict(list)
for L in (168,336,672):
 k=(N+L-1)//L
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(DRAWS,k),dtype=np.int64)
 dig=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()
 c=crit[L];assert c['starts_sha256']==dig
 boot=np.empty((DRAWS,36));offsets=np.arange(L,dtype=np.int64)
 for a in range(0,DRAWS,64):
  z=starts[a:a+64];ix=((z[:,:,None]+offsets[None,None,:])%N).reshape(len(z),-1)[:,:N]
  weights=np.array([np.bincount(row,minlength=N) for row in ix],dtype=np.float64)
  assert np.all(weights.sum(axis=1)==N)
  sums=weights@D
  den=np.column_stack([weights[:,:n].sum(axis=1) for n in sorted(set(ns))])
  den=den[:,[sorted(set(ns)).index(n) for n in ns]]
  with np.errstate(divide='ignore',invalid='ignore'):boot[a:a+len(z)]=np.where(den>0,sums/den,np.nan)
 valid=np.isfinite(boot).sum(axis=0);assert np.all(valid>=9500)
 boot[:,const]=base[const];sd=np.nanstd(boot,axis=0,ddof=1);sd[const]=0
 assert np.all(sd[non]>0)
 joint=np.isfinite(boot[:,non]).all(axis=1);assert joint.sum()>=9500
 if non.any():
  z=np.sort(np.max(np.abs((boot[joint][:,non]-base[non])/sd[non]),axis=1));cv=float(z[math.ceil(.95*(len(z)-1))])
 else:cv=0.
 assert int(c['joint_valid_draws'])==joint.sum() and int(c['nonconstant'])==non.sum() and int(c['constant'])==const.sum()
 close('critical_value',cv,c['critical_value'])
 for i,k in enumerate(keys):
  r=intervals[(*k,L)]
  assert r['primary']==str(L==336) and int(r['n'])==ns[i] and int(r['valid_draws'])==valid[i]
  assert r['status']==('constant' if const[i] else 'resolved')
  # Exact sign counts are required. If an arithmetic tie differs, fail and inspect.
  assert tuple(int(r[v]) for v in ('wins','ties','losses'))==signcounts[i],f'paired sign counts {k}'
  lo,hi=base[i]-cv*sd[i],base[i]+cv*sd[i]
  nominal=np.nanquantile(boot[:,i],[.025,.975])
  for name,v in [('delta',base[i]),('bootstrap_sd',sd[i]),('nominal_lo',nominal[0]),('nominal_hi',nominal[1]),('adjusted_lo',lo),('adjusted_hi',hi)]:close('interval_'+name,v,r[name])
  upper[k].append(hi)
for i,k in enumerate(keys):
 r=classes[k];close('classification_delta',base[i],r['delta'])
 status='robust' if base[i]<0 and max(upper[k])<0 else 'suggestive' if base[i]<0 else 'no_observed_improvement'
 assert r['classification']==status
with (out/'replay.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['quantity','comparisons','max_abs_discrepancy'])
 for k in sorted(checks):w.writerow([k,checks[k],errors[k]])
gate='PASS_COV_SCORE_REPLAY 40 24 36 108 30000 zero assessment'
(out/'gate.log').write_text(gate+'\n');print(gate)
