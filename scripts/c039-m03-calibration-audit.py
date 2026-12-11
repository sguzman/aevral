"""Independent fixed-cutoff calibration reconstruction; never joins assessment outcomes."""
import csv,collections,math,pathlib,sys,statistics
from statistics import NormalDist
from functools import reduce
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);rd=lambda k,n:pd.read_csv(p/k/n,float_precision='round_trip')
lab=rd('b00','preassessment.csv');av=rd('b00','assessment-features.csv')
assert len(lab)==2428 and len(av)==598 and 'actual_pp' not in av
assert (lab.target_available_et_date<='2021-01-01').all() and (lab.origin_et_month<'2021-01').all()
F,P,S,C,D,R,T,Q=[rd('cal',n+'.csv') for n in ['fits','preprocessing','support','coefficients','point-predictions','residuals','distribution-parameters','probabilistic-predictions']]
assert len(F)==44 and len(P)==528 and len(D)==1016 and len(R)==1016 and len(T)==20 and len(Q)==2392 and 'actual_pp' not in Q
grid=pd.read_csv('results/C039/m02-support/grid.csv');assert len(grid)==44
calkeys=pd.read_csv('results/C039/m02-support/calibration-keys.csv');assert len(calkeys)==508
err=collections.defaultdict(float);count=collections.Counter();residuals=collections.defaultdict(list);seen=set()
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def ck(k,a,b,tol=1e-10):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);assert a.shape==b.shape,(k,a.shape,b.shape)
 e=float(np.max(abs(a-b))) if a.size else 0.;assert e<=tol,(k,e);err[k]=max(err[k],e)
def sub(d,t,h,cut):return d[(d.target==t)&(d.horizon==h)&(d.cutoff==cut)]
names=['lag'+str(i) for i in range(2,14)]
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month')
 for year in range(2016,2021):
  cut=f'{year}-01-01';end=f'{year+1}-01-01'
  tr=g[(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)]
  ev=g[(g.origin_et_month>=cut[:7])&(g.origin_et_month<end[:7])&(g.target_available_et_date<='2021-01-01')]
  if not len(ev):assert sub(F,t,h,cut).empty;continue
  gg=sub(grid,t,h,cut);assert len(gg)==1 and (gg.n_train.iloc[0],gg.n_eval.iloc[0])==(len(tr),len(ev));n=len(tr);assert n>=24
  f=sub(F,t,h,cut);assert len(f)==1;f=f.iloc[0]
  pp=sub(P,t,h,cut).sort_values('feature');assert list(pp.feature)==sorted(names)
  support=sub(S,t,h,cut);assert list(support[support.role=='train'].origin)==list(tr.origin_et_month) and list(support[support.role=='eval'].origin)==list(ev.origin_et_month)
  assert list(support[support.role=='train'].available)==list(tr.target_available_et_date) and list(support[support.role=='eval'].available)==list(ev.target_available_et_date)
  count['support']+=len(support)
  prior=set();kept=[];means=[];scales=[]
  for row in pp.itertuples(index=False):
   a=tr[row.feature].to_numpy();v=a[np.isfinite(a)];k=len(v);assert row.finite==k
   if k<24 or 4*k<n:status='coverage'
   else:
    m=seq(v)/k;sd=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n)
    if sd<=1e-12:status='constant'
    else:
     key=tuple(None if np.isnan(q) else float(q) for q in a);status='duplicate' if key in prior else 'kept';prior.add(key)
   assert row.status==status;count['preprocessing']+=1
   if status=='kept':ck('mean',row.mean,m);ck('scale',row.scale,sd);kept.append(row.feature);means.append(m);scales.append(sd)
  X=np.nan_to_num((tr[kept].to_numpy()-means)/scales);V=np.nan_to_num((ev[kept].to_numpy()-means)/scales);y=tr.actual_pp.to_numpy();yc=y-y.mean()
  w=np.linalg.solve(X.T@X+n*10*np.eye(len(kept)),X.T@yc);cc=sub(C,t,h,cut).sort_values('feature')
  assert list(cc.feature)==kept and (f.n_train,f.n_eval,f.n_features)==(n,len(ev),len(kept))
  ck('ridge_coefficients',w,cc.weight);ck('intercept',f.intercept,y.mean());ck('KKT',f.kkt_residual,np.max(abs(X.T@(X@w-yc)/n+10*w)))
  count['coefficients']+=len(cc);count['fits']+=1
  for recipe,pred in [('zero',np.zeros(len(ev))),('cpi_ridge10',y.mean()+V@w)]:
   d=sub(D,t,h,cut);d=d[d.recipe==recipe].sort_values('origin')
   assert list(d.origin)==list(ev.origin_et_month) and list(d.available)==list(ev.target_available_et_date);ck('historical_actual',d.actual_pp,ev.actual_pp,0.);ck('inner_forecast',d.prediction_pp,pred)
   for row in d.itertuples(index=False):
    k=(t,h,recipe,row.origin);assert k not in seen;seen.add(k);residuals[t,h,recipe].append(row.actual_pp-row.prediction_pp)
   count['inner_predictions']+=len(d)
assert count['fits']==44 and count['preprocessing']==528 and count['coefficients']==len(C) and count['support']==len(S) and count['inner_predictions']==1016 and len(seen)==1016
expected={(r.target,r.horizon,r.origin) for r in calkeys.itertuples(index=False)}
assert {(t,h,o) for t,h,r,o in seen}==expected
outer=pd.concat([rd('stage','reused-predictions.csv'),rd('stage','deterministic-predictions.csv'),rd('batch','assessment-predictions.csv')],ignore_index=True)
assert 'actual_pp' not in outer
outer=outer[((outer.family=='b01')&(outer.recipe=='zero'))|((outer.family=='m01')&(outer.recipe=='cpi_ridge10'))];assert len(outer)==1196
N=NormalDist()
for (t,h,recipe),res in residuals.items():
 v=np.sort(res);n=len(v);rr=R[(R.target==t)&(R.horizon==h)&(R.recipe==recipe)].sort_values('index');assert list(rr['index'])==list(range(n));ck('residuals',rr.residual,v,0.)
 mu=v.mean();sd=max(.001,v.std(ddof=1));half=np.abs(v[:,None]-v[None,:]).mean()/2
 par=T[(T.target==t)&(T.horizon==h)&(T.recipe==recipe)];assert len(par)==1 and par.n_calibration.iloc[0]==n
 ck('parameters',par[['residual_mean','residual_sd','empirical_pair_half']].iloc[0],[mu,sd,half]);count['residuals']+=n
 points=outer[(outer.target==t)&(outer.horizon==h)&(outer.recipe==recipe)].set_index('origin_et_month')
 for dist in ['empirical','gaussian']:
  d=Q[(Q.target==t)&(Q.horizon==h)&(Q.recipe==recipe)&(Q.distribution==dist)]
  assert d.origin_et_month.is_unique and set(d.origin_et_month)==set(points.index)
  for row in d.itertuples(index=False):
   point=points.loc[row.origin_et_month].prediction_pp;ck('point_parity',row.point_pp,point,0.);assert row.n_calibration==n
   if dist=='empirical':
    vals=point+v;p0=np.mean(vals>0);p2=np.mean(vals>=.2);q=lambda a:vals[math.ceil(a*n)-1]
   else:
    loc=point+mu;p0=N.cdf(loc/sd);p2=N.cdf((loc-.2)/sd);q=lambda a:loc+sd*N.inv_cdf(a)
   ck('probabilities',[row.p_positive,row.p_ge_point2],[p0,p2])
   bounds=[q(x) for level in [.5,.8,.95] for x in [(1-level)/2,(1+level)/2]]
   ck('intervals',[row.lo50,row.hi50,row.lo80,row.hi80,row.lo95,row.hi95],bounds);count['distributions']+=1
assert count['distributions']==2392 and count['residuals']==1016
print(dict(count));print(dict(err));print('PASS')
