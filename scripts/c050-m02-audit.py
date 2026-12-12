"""C050 independent scalar distribution scoring and direct-index bootstrap replay."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np
panel,pred,scored,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
N=8784; B=10000; START=1704067200
syms=('BTCUSDT','ETHUSDT'); hs=(1,6,24,168)
recipes=('normal_static','t5_static','empirical_static','normal_persistence','normal_multiscale','t5_multiscale','empirical_multiscale')
grid=(10,25,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,975,990)
levels=[q/1000 for q in grid]
assert np.__version__=='2.3.5'
def key(r):return (r['symbol'],int(r['horizon_hours']),r['recipe'])
def load(name,keyfn,n):
 with (scored/name).open() as f:rows=list(csv.DictReader(f))
 d={keyfn(r):r for r in rows};assert len(rows)==len(d)==n
 return d
metrics=load('metrics.csv',key,56)
quantiles=load('quantiles.csv',lambda r:(*key(r),int(r['q_thousand'])),1288)
coverage=load('coverage.csv',lambda r:(*key(r),int(r['nominal_percent'])),280)
reliability=load('reliability.csv',lambda r:(*key(r),int(r['bin'])),560)
attribution=load('attribution.csv',lambda r:(r['symbol'],int(r['horizon_hours']),r['candidate'],r['same_family_static']),32)
intervals=load('intervals.csv',lambda r:(*key(r),int(r['block_hours'])),144)
crit=load('critical.csv',lambda r:int(r['block_hours']),3)
classes=load('classification.csv',key,48)
errors=collections.defaultdict(float);checks=collections.Counter()
def close(name,v,ref):
 v=float(v);ref=float(ref);e=abs(v-ref)
 assert math.isfinite(v) and math.isfinite(ref) and e<=1e-10+1e-8*abs(ref),f'mismatch {name}: {v} vs {ref}'
 errors[name]=max(errors[name],e);checks[name]+=1
def mean(a):return math.fsum(a)/len(a)
actual={}
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']!='development':continue
  s,h,o=r['symbol'],int(r['horizon_hours']),int(r['origin_epoch'])
  k=s,h,o;assert k not in actual and s in syms and h in hs and START<=o<START+(N-h)*3600 and o%3600==0
  actual[k]=float(r['future_return']);assert math.isfinite(actual[k])
assert len(actual)==2*sum(N-h for h in hs)
keys=[];deltas=[];means=[];ns=[];signcounts=[];const=[];nread=0
with pred.open() as f:
 it=csv.DictReader(f)
 assert it.fieldnames==['symbol','horizon_hours','recipe','origin_epoch','location','scale','p_positive']+[f'q{q:03}' for q in grid]
 for s in syms:
  for h in hs:
   n=N-h
   losses=[[] for _ in recipes];briers=[[] for _ in recipes];density=[[] for _ in recipes]
   qloss=[[[] for _ in grid] for _ in recipes]
   below=[[0]*23 for _ in recipes];ateq=[[0]*23 for _ in recipes]
   cov=[[0]*5 for _ in recipes];width=[[[] for _ in range(5)] for _ in recipes]
   bins=[[[[],0] for _ in range(10)] for _ in recipes]
   endpoints=[(50,250,750),(80,100,900),(90,50,950),(95,25,975),(98,10,990)]
   ix=[(grid.index(l),grid.index(u)) for _,l,u in endpoints]
   for i in range(n):
    o=START+i*3600;y=actual[s,h,o];event=int(y>0)
    for j,recipe in enumerate(recipes):
     r=next(it);assert key(r)==(s,h,recipe) and int(r['origin_epoch'])==o
     prob=float(r['p_positive']);q=[float(r[f'q{z:03}']) for z in grid]
     assert 0<=prob<=1 and all(map(math.isfinite,q)) and all(a<=b for a,b in zip(q,q[1:]))
     vals=[]
     for k,(p,v) in enumerate(zip(levels,q)):
      # Scalar asymmetric absolute error, independent of vectorized max.
      d=y-v;pl=p*d if d>=0 else (1-p)*(-d)
      vals.append(pl);qloss[j][k].append(pl)
      below[j][k]+=y<v;ateq[j][k]+=y<=v
     losses[j].append(mean(vals));briers[j].append((prob-event)**2)
     if j in (2,6):
      if j==2:assert r['location']==r['scale']==''
      else:assert math.isfinite(float(r['location'])) and 0<float(r['scale'])<math.inf
     else:
      mu,scale=float(r['location']),float(r['scale']);assert math.isfinite(mu) and 0<scale<math.inf
      z=(y-mu)/scale
      if j in (1,5):
       lp=math.lgamma(3)-math.lgamma(2.5)-.5*math.log(5*math.pi)-math.log(scale)-3*math.log1p(z*z/5)
      else:lp=-.5*(math.log(2*math.pi)+z*z)-math.log(scale)
      density[j].append(-lp)
     for k,(l,u) in enumerate(ix):
      cov[j][k]+=q[l]<=y<=q[u];width[j][k].append(q[u]-q[l])
     b=min(int(prob*10),9);bins[j][b][0].append(prob);bins[j][b][1]+=event
     nread+=1
   for j,recipe in enumerate(recipes):
    k=s,h,recipe;r=metrics[k];assert int(r['n'])==n
    close('mean_pinball',mean(losses[j]),r['mean_pinball']);close('brier',mean(briers[j]),r['brier'])
    if j in (2,6):assert r['mean_negative_log_density']==''
    else:close('mean_negative_log_density',mean(density[j]),r['mean_negative_log_density'])
    for z,l in enumerate(grid):
     r=quantiles[(*k,l)];assert int(r['n'])==n
     close('quantile_pinball',mean(qloss[j][z]),r['mean_pinball'])
     close('quantile_p_below',below[j][z]/n,r['p_below']);close('quantile_p_at_or_below',ateq[j][z]/n,r['p_at_or_below'])
    for z,(nom,_,_) in enumerate(endpoints):
     r=coverage[(*k,nom)];assert int(r['n'])==n
     close('coverage',cov[j][z]/n,r['coverage']);close('width',mean(width[j][z]),r['mean_width'])
    for b,(ps,events) in enumerate(bins[j]):
     r=reliability[(*k,b)];assert int(r['n'])==len(ps)
     if ps:close('bin_probability',mean(ps),r['mean_probability']);close('bin_event_rate',events/len(ps),r['event_rate'])
     else:assert r['mean_probability']==r['event_rate']==''
   for j,k in ((3,0),(4,0),(5,1),(6,2)):
    r=attribution[s,h,recipes[j],recipes[k]];assert int(r['n'])==n
    close('same_family_delta',mean([x-y for x,y in zip(losses[j],losses[k])]),r['mean_pinball_delta'])
   for j,recipe in enumerate(recipes[1:],1):
    d=[x-y for x,y in zip(losses[j],losses[0])]
    keys.append((s,h,recipe));means.append(mean(d));ns.append(n)
    signcounts.append((sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d)))
    const.append(all(v==d[0] for v in d));deltas.append(d+[0.]*(N-n))
 assert next(it,None) is None
assert nread==489118 and len(keys)==48
D=np.array(deltas,dtype=np.float64).T.copy();base=np.array(means);const=np.array(const);non=~const
upper=collections.defaultdict(list)
for L in (168,336,672):
 k=(N+L-1)//L
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(B,k),dtype=np.int64)
 dig=hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()
 c=crit[L];assert c['starts_sha256']==dig
 boot=np.empty((B,48));offsets=np.arange(L,dtype=np.int64)
 for a in range(0,B,64):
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
gate='PASS_DIST_SCORE_REPLAY 56 1288 280 560 32 48 144 30000 zero assessment'
(out/'gate.log').write_text(gate+'\n');print(gate)
