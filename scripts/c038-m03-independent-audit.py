"""Independent C038 replay of rank, complexity, and simultaneous inference.
Uses direct grouped errors and independent count-weighted resampling.
"""
import pathlib,sys,hashlib,zipfile,io,csv,math,collections
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def restore(name,digest):
 raw=(p/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
 z=zipfile.ZipFile(io.BytesIO(raw))
 for line in z.read('EVIDENCE.sha256').decode().splitlines():
  h,n=line.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
 return z
inv=restore('inventory.zip','3074d74980dbdb55bf6c9a965ae2de910bbc365b06b01416835b15e9b3d945ec')
m1=restore('rankings.zip','d5fbc6910d83976a5dc7ca4803b0d4e12c14f77230951f5a4d80b364daa96ecb')
m2=restore('inference.zip','85c23767f658fc946687c27b655ca526045825a4157229b870270775352dceaa')
rd=lambda z,n:pd.read_csv(z.open(n),float_precision='round_trip')
D=rd(inv,'matched-development.csv');C=rd(inv,'fit-measurements.csv')
R=rd(m1,'rankings.csv');F=rd(m1,'fold-rankings.csv');L=rd(m1,'family-leaders.csv');A=rd(m1,'matched-ablations.csv');P=rd(m1,'complexity-pareto.csv')
S=rd(m2,'simultaneous-paired.csv');K=rd(m2,'critical-values.csv')
assert [len(v) for v in [D,C,R,F,L,A,P,S,K]]==[171360,19980,2040,6120,230,930,1050,14940,30]
keys=['target','horizon','family','recipe'];mem=pd.read_csv('results/C037/m00/slice-membership.csv').set_index(['target','horizon','fold','origin'])
assert mem.index.is_unique and len(mem)==840
lock=pd.read_csv('campaigns/038-inflation-tournament/M01-contrasts.csv');assert len(lock)==93
err={};count=collections.Counter()
def ck(name,a,b,tol=1e-10):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);assert a.shape==b.shape,(name,a.shape,b.shape)
 e=float(np.max(abs(a-b))) if a.size else 0.;assert e<=tol,(name,e);err[name]=max(err.get(name,0.),e)
def metric(v):
 e=np.asarray(v);return [len(e),np.mean(abs(e)),np.sqrt(np.mean(e*e)),np.mean(e)]
def minranks(x):
 # Exact ties use the committed full-precision metric after independent numeric verification.
 return np.searchsorted(np.sort(x),x,side='left')+1
summary=[]
for (t,h),g in D.groupby(['target','horizon'],sort=True):
 records={};actual=None;keyset=None
 for (family,recipe),v in g.groupby(['family','recipe']):
  v=v.sort_values(['fold','origin']);idx=list(zip(v.fold,v.origin));y=v.actual_pp.to_numpy()
  if keyset is None:keyset=idx;actual=y
  assert idx==keyset;ck('actual_parity',y,actual,1e-12)
  records[family,recipe]=v.prediction_pp.to_numpy()-y
 assert len(records)==204 and len(keyset)==84
 regimes=np.array([mem.loc[t,h,f,o].regime for f,o in keyset]);folds=np.array([f for f,o in keyset])
 assert set(folds)=={'D1','D2','D3'}
 r=R[(R.target==t)&(R.horizon==h)].set_index(['family','recipe']);f=F[(F.target==t)&(F.horizon==h)].set_index(['family','recipe','fold'])
 for key,e in records.items():
  a=r.loc[key];ck('pooled',metric(e),[a.n,a.mae_pp,a.rmse_pp,a.bias_pp])
  fold_mae=[];fold_rank=[]
  for ff in ['D1','D2','D3']:
   b=f.loc[(*key,ff)];ck('fold',metric(e[folds==ff]),[b.n,b.mae_pp,b.rmse_pp,b.bias_pp]);count['fold']+=1
   fold_mae.append(b.mae_pp);fold_rank.append(b['rank'])
  rg=[np.mean(abs(e[regimes==z])) for z in set(regimes) if sum(regimes==z)>=12]
  ck('robustness',[max(fold_mae),np.mean(fold_rank),np.std(fold_rank),max(rg)],[a.worst_fold_mae_pp,a.mean_fold_rank,a.sd_fold_rank,a.worst_supported_regime_mae_pp])
  ck('ratios',[a.mae_pp/r.loc['b01','latest'].mae_pp,a.mae_pp/r.loc['b01','mean12'].mae_pp],[a.ratio_vs_latest,a.ratio_vs_mean12])
  count['pooled']+=1
 assert np.array_equal(minranks(r.mae_pp.to_numpy()),r['rank'].to_numpy())
 for ff,v in f.groupby(level='fold'):assert np.array_equal(minranks(v.mae_pp.to_numpy()),v['rank'].to_numpy())
 for family,v in r.groupby(level='family'):
  a=L[(L.target==t)&(L.horizon==h)&(L.family==family)];assert len(a)==1
  winner=min(v.iterrows(),key=lambda x:(x[1].mae_pp,x[0][1]))[0][1]
  assert a.recipe.iloc[0]==winner;count['family']+=1
 pp=P[(P.target==t)&(P.horizon==h)]
 for row in pp.itertuples(index=False):
  c=C[(C.target==t)&(C.horizon==h)&(C.family==row.family)&(C.recipe==row.recipe)&(C.field==row.axis)&(C.status=='passed')]
  assert len(c)==3 and set(c.fold)=={'D1','D2','D3'} and row.complete and row.folds_measured==3
  v=c.value.astype(float);ck('complexity',[v.mean(),v.min(),v.max()],[row.mean_complexity,row.min_complexity,row.max_complexity])
  peers=pp[pp.axis==row.axis];dom=any((q.mean_complexity<=row.mean_complexity and q.mae_pp<=row.mae_pp and (q.mean_complexity<row.mean_complexity or q.mae_pp<row.mae_pp)) for q in peers.itertuples(index=False))
  assert row.pareto== (not dom);count['complexity']+=1
 # Independent contrast inventory and direct paired loss differences.
 names=list(sorted(records));latest=('b01','latest');mean=('b01','mean12')
 pairs=[('vs_latest',*v,*latest) for v in names if v!=latest]+[('vs_mean12',*v,*mean) for v in names if v not in [latest,mean]]+list(lock.itertuples(index=False,name=None))
 assert len(pairs)==498 and len(set(pairs))==498
 diff=np.array([abs(records[nf,nr])-abs(records[bf,br]) for _,nf,nr,bf,br in pairs])
 mean_delta=diff.mean(axis=1)
 ab=A[(A.target==t)&(A.horizon==h)].set_index(['contrast','new_family','new_recipe','control_family','control_recipe'])
 for i,pair in enumerate(pairs):
  if pair[0].startswith('vs_'):continue
  a=ab.loc[pair];d=diff[i];ck('ablation',d.mean(),a.delta_mae_pp)
  assert [sum(d<0),sum(d==0),sum(d>0)]==[a.wins,a.ties,a.losses];count['ablations']+=1
 for block in (6,12,24):
  rng=np.random.default_rng(20261211);counts=np.zeros((10000,84),dtype=np.int16);offset=0
  for ff in ['D1','D2','D3']:
   n=sum(folds==ff);starts=rng.integers(0,n,size=(10000,math.ceil(n/block)))
   # Rebuild each block using explicit position offsets rather than the primary vectorized index construction.
   for j in range(n):
    at=(starts[:,j//block]+j%block)%n+offset
    counts[np.arange(10000),at]+=1
   offset+=n
  assert np.all(counts.sum(1)==84)
  draw=(counts.astype(float)/84)@diff.T;sd=np.std(draw,axis=0,ddof=1)
  constant=np.array([all(v==d[0] for v in d) for d in diff]);degenerate=constant|(np.ptp(draw,axis=0)==0)|(sd==0);ok=~degenerate
  maxstat=np.max(abs((draw[:,ok]-mean_delta[ok])/sd[ok]),axis=1)
  critical=np.sort(maxstat)[math.ceil(.995*(len(maxstat)-1))]
  q=K[(K.target==t)&(K.horizon==h)&(K.block_months==block)].iloc[0]
  ck('critical',critical,q.critical_value);assert [sum(ok),sum(constant),sum(degenerate&~constant)]==[q.nondegenerate,q.constant,q.unresolved]
  ss=S[(S.target==t)&(S.horizon==h)&(S.block_months==block)].set_index(['contrast','new_family','new_recipe','control_family','control_recipe'])
  assert ss.index.is_unique and len(ss)==498
  lo,hi=np.percentile(draw,[2.5,97.5],axis=0)
  for i,pair in enumerate(pairs):
   a=ss.loc[pair];d=diff[i]
   ck('bootstrap',[mean_delta[i],sd[i],lo[i],hi[i]],[a.delta_mae_pp,a.bootstrap_sd,a.nominal_lo,a.nominal_hi])
   assert a.primary==(block==max(6,h))
   assert [sum(d<0),sum(d==0),sum(d>0)]==[a.wins,a.ties,a.losses]
   if constant[i]:assert a.status=='constant';ck('adjusted',[mean_delta[i]]*2,[a.simultaneous_lo,a.simultaneous_hi])
   elif degenerate[i]:assert a.status=='unresolved' and np.isnan(a.simultaneous_lo) and np.isnan(a.simultaneous_hi)
   else:assert a.status=='resolved';ck('adjusted',[mean_delta[i]-critical*sd[i],mean_delta[i]+critical*sd[i]],[a.simultaneous_lo,a.simultaneous_hi])
   count['intervals']+=1
  count['critical']+=1
 print(t,h,dict(count),flush=True)
assert dict(count)=={'fold':6120,'pooled':2040,'family':230,'complexity':1050,'ablations':930,'intervals':14940,'critical':30}
print(dict(count));print(err);print('PASS')
