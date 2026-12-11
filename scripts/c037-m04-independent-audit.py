"""Independent C037 calibration reconstruction from immutable preassessment labels.
NumPy solves ridge; direct pairwise empirical CRPS and erfc Gaussian formulas.
"""
import sys,pathlib,hashlib,zipfile,io,math
import numpy as np,pandas as pd
from statistics import NormalDist
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def restore(name,digest,manifest):
 raw=(p/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
 z=zipfile.ZipFile(io.BytesIO(raw))
 for l in z.read(manifest).decode().splitlines():
  h,n=l.split();assert hashlib.sha256(z.read(str(pathlib.PurePosixPath(manifest).parent/n))).hexdigest()==h
 return z
b=restore('b00.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f','b00/EVIDENCE.sha256')
z=restore('m03.zip','f429d5bfa8a74ab9983467f3849bffb5ebc825439936052ef8ada116048ae15b','EVIDENCE.sha256')
rd=lambda z,n:pd.read_csv(z.open(n),float_precision='round_trip')
lab=rd(b,'b00/preassessment.csv');assert len(lab)==2428 and (lab.target_available_et_date<='2021-01-01').all() and lab.partition.isin(['train','development','gap']).all()
grid=pd.read_csv('campaigns/037-inflation-regimes/M03-calibration-grid.csv',keep_default_na=False)
F,C,P,S,D,Q,A,M,B=[rd(z,n+'.csv') for n in ['fits','coefficients','preprocessing','support','point-predictions','probabilistic-predictions','distribution-parameters','probabilistic-metrics','calibration-bins']]
assert len(grid)==len(F)==162 and len(P)==1944 and len(D)==4728 and len(Q)==3360 and len(A)==60 and len(M)==160 and len(B)==1600
keys=['target','horizon','fold','stage','cutoff'];names=['lag'+str(i) for i in range(2,14)]
errs={};counts={'support':0,'coefficients':0,'preprocessing':0,'point':0,'distributions':0,'metrics':0,'bins':0}
def ck(name,a,b,tol=1e-10):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);assert a.shape==b.shape,(name,a.shape,b.shape)
 e=float(np.max(np.abs(a-b))) if a.size else 0.;assert e<=tol,(name,e);errs[name]=max(errs.get(name,0.),e)
def sub(df,k):
 mask=np.ones(len(df),dtype=bool)
 for col,v in zip(keys,k):mask&=df[col]==v
 return df[mask]
for r in grid.itertuples(index=False):
 t,h,f,stage,outer,cut,end,nt,ne=r;k=(t,h,f,stage,cut)
 g=lab[(lab.target==t)&(lab.horizon==h)].sort_values('origin_et_month')
 train=g[(g.partition!='gap')&(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)]
 ev=g[(g.partition!='gap')&(g.origin_et_month>=cut[:7])&(g.origin_et_month<end[:7])&(g.target_available_et_date<=outer)] if stage=='inner' else g[(g.partition=='development')&(g.development_fold==f)]
 assert len(train)==nt and len(ev)==ne
 s=sub(S,k)
 for v,role in [(train,'train'),(ev,'eval')]:
  a=s[s.role==role].sort_values('origin');assert list(a.origin)==list(v.origin_et_month) and list(a.available)==list(v.target_available_et_date)
 counts['support']+=len(s)
 prep=sub(P,k).sort_values('feature');assert list(prep.feature)==sorted(names)
 seen=set();kept=[];means=[];scales=[]
 for a in prep.itertuples(index=False):
  x=train[a.feature].to_numpy();v=x[np.isfinite(x)];n=len(v);assert n==a.finite
  if n<24 or 4*n<nt:status='coverage'
  else:
   mu=v.mean();sd=np.sqrt(np.sum((v-mu)**2)/nt)
   if sd<=1e-12:status='constant'
   else:
    bits=tuple(None if np.isnan(y) else float(y) for y in x);status='duplicate' if bits in seen else 'kept';seen.add(bits)
  assert status==a.status
  if status=='kept':
   ck('preprocessing_mean',mu,a.mean);ck('preprocessing_scale',sd,a.scale);kept.append(a.feature);means.append(mu);scales.append(sd)
  counts['preprocessing']+=1
 x=np.nan_to_num((train[kept].to_numpy()-means)/scales);v=np.nan_to_num((ev[kept].to_numpy()-means)/scales)
 y=train.actual_pp.to_numpy();mu=y.mean();w=np.linalg.solve(x.T@x+10*nt*np.eye(len(kept)),x.T@(y-mu))
 fit=sub(F,k);assert len(fit)==1 and tuple(fit[['n_train','n_eval','n_features']].iloc[0])==(nt,ne,len(kept))
 ck('intercept',mu,fit.intercept.iloc[0]);ck('kkt',np.max(np.abs(x.T@(x@w-(y-mu))/nt+10*w)),fit.kkt_residual.iloc[0])
 c=sub(C,k).sort_values('feature');assert list(c.feature)==kept;ck('weights',w,c.weight);counts['coefficients']+=len(c)
 d=sub(D,k)
 for recipe,pred in [('cpi_ridge10',mu+v@w),('zero',np.zeros(ne))]:
  a=d[d.recipe==recipe].sort_values('origin');assert list(a.origin)==list(ev.origin_et_month) and list(a.available)==list(ev.target_available_et_date)
  ck('point',pred,a.prediction_pp);ck('actual',ev.actual_pp,a.actual_pp);counts['point']+=len(a)
assert counts['support']==len(S) and counts['coefficients']==len(C) and counts['point']==len(D)
# Distribution reconstruction from independently checked point predictions. Use direct pairwise CRPS.
cdf=lambda x:.5*math.erfc(-x/math.sqrt(2))
for (t,h,f,r),g in D.groupby(['target','horizon','fold','recipe']):
 inner=g[g.stage=='inner'];outer=g[g.stage=='outer'];e=inner.actual_pp.to_numpy()-inner.prediction_pp.to_numpy();n=len(e)
 mu=e.mean();sd=max(.001,e.std(ddof=1));half=np.abs(e[:,None]-e[None,:]).mean()/2
 a=A[(A.target==t)&(A.horizon==h)&(A.fold==f)&(A.recipe==r)];assert len(a)==1 and a.n_calibration.iloc[0]==n
 ck('parameters',[mu,sd,half],a[['residual_mean','residual_sd','empirical_pair_half']].iloc[0])
 for row in outer.itertuples(index=False):
  pred=row.prediction_pp;y=row.actual_pp
  q=Q[(Q.target==t)&(Q.horizon==h)&(Q.fold==f)&(Q.recipe==r)&(Q.origin==row.origin)]
  assert len(q)==2
  for d in q.itertuples(index=False):
   assert d.n_calibration==n;ck('distribution_point',[pred,y],[d.point_pp,d.actual_pp])
   if d.distribution=='empirical':
    x=np.sort(pred+e);prob=[np.mean(x>0),np.mean(x>=.2)];crps=np.mean(abs(x-y))-half
    quant=lambda p:x[max(0,min(n-1,math.ceil(p*n)-1))]
   else:
    assert d.distribution=='gaussian';loc=pred+mu;prob=[cdf(loc/sd),cdf((loc-.2)/sd)]
    zz=(y-loc)/sd;crps=sd*(zz*(2*cdf(zz)-1)+math.sqrt(2/math.pi)*math.exp(-zz*zz/2)-1/math.sqrt(math.pi))
    quant=lambda p:loc+sd*NormalDist().inv_cdf(p)
   events=[int(y>0),int(y>=.2)];assert events==[d.event_positive,d.event_ge_point2]
   ck('probability',prob,[d.p_positive,d.p_ge_point2]);ck('crps',max(0,crps),d.crps)
   ck('brier',[(p-o)**2 for p,o in zip(prob,events)],[d.brier_positive,d.brier_ge_point2])
   assert [int((p>=.5)==bool(o)) for p,o in zip(prob,events)]==[d.accuracy_positive,d.accuracy_ge_point2]
   for level in [50,80,95]:
    lo=quant((1-level/100)/2);hi=quant((1+level/100)/2)
    ck('interval',[lo,hi],[getattr(d,'lo'+str(level)),getattr(d,'hi'+str(level))]);assert int(lo<=y<=hi)==getattr(d,'covered'+str(level))
   counts['distributions']+=1
assert counts['distributions']==3360
for a in M.itertuples(index=False):
 q=Q[(Q.target==a.target)&(Q.horizon==a.horizon)&(Q.recipe==a.recipe)&(Q.distribution==a.distribution)]
 if a.fold!='ALL':q=q[q.fold==a.fold]
 assert len(q)==a.n
 for col in ['crps','brier_positive','brier_ge_point2','accuracy_positive','accuracy_ge_point2']:ck('metrics',q[col].mean(),getattr(a,col))
 for level in ['50','80','95']:
  ck('coverage',q['covered'+level].mean(),getattr(a,'coverage'+level));ck('width',(q['hi'+level]-q['lo'+level]).mean(),getattr(a,'width'+level))
 counts['metrics']+=1
 for event,prob,obs in [('positive','p_positive','event_positive'),('ge_point2','p_ge_point2','event_ge_point2')]:
  bs=B[(B.target==a.target)&(B.horizon==a.horizon)&(B.fold==a.fold)&(B.recipe==a.recipe)&(B.distribution==a.distribution)&(B.event==event)]
  assert len(bs)==5
  for row in bs.itertuples(index=False):
   x=q[np.minimum(4,(q[prob]*5).astype(int))==row.bin];assert len(x)==row.n
   if len(x):ck('bin',[x[prob].mean(),x[obs].mean()],[row.mean_probability,row.event_frequency])
   else:assert np.isnan(row.mean_probability) and np.isnan(row.event_frequency)
   counts['bins']+=1
assert counts['metrics']==160 and counts['bins']==1600
# Fixed paired contrasts: ridge vs zero within each distribution, Gaussian vs empirical within each point recipe.
rows=[]
for (t,h),g in Q.groupby(['target','horizon']):
 idx=['fold','origin'];contrasts=[(('cpi_ridge10',d),('zero',d)) for d in ['empirical','gaussian']]+[((r,'gaussian'),(r,'empirical')) for r in ['zero','cpi_ridge10']]
 for new,old in contrasts:
  a=g[(g.recipe==new[0])&(g.distribution==new[1])].set_index(idx).sort_index();b=g[(g.recipe==old[0])&(g.distribution==old[1])].set_index(idx).sort_index()
  assert len(a)==len(b)==84 and a.index.equals(b.index)
  for length in [6,12,24]:
   rng=np.random.default_rng(20261211);ids=[];off=0
   for f,x in a.groupby(level='fold',sort=True):
    n=len(x);starts=rng.integers(0,n,size=(10000,(n+length-1)//length));ids.append(((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+off);off+=n
   ix=np.concatenate(ids,axis=1)
   for metric in ['crps','brier_positive','brier_ge_point2']:
    delta=(a[metric]-b[metric]).to_numpy();lo,hi=np.quantile(delta[ix].mean(1),[.025,.975]);rows.append([t,h,*new,*old,metric,length,length==max(6,h),delta.mean(),lo,hi])
assert len(rows)==360
pd.DataFrame(rows,columns=['target','horizon','new_recipe','new_distribution','control_recipe','control_distribution','metric','block_months','primary','delta','ci_low','ci_high']).to_csv(out/'probability-paired.csv',index=False,float_format='%.17g')
print(counts);print(errs);print('PASS')
