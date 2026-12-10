"""Independent replay of the fixed quarterly predictions and D1 hybrid fits."""
import numpy as np,pandas as pd,sys,pathlib
p=pathlib.Path(sys.argv[1]);o=pathlib.Path(sys.argv[2])
rd=lambda n:pd.read_csv(p/(n+'.csv'),float_precision='round_trip')
C=rd('cases');D=rd('predictions');F=rd('fits');P=rd('parameters')
assert len(D)==1020 and len(F)==15 and len(P)==20 and not D.duplicated(['series','horizon','survey_quarter','recipe']).any()
assert (C.last_available<C.release_date).all() and (C.release_date<C.target_available).all() and (C.target_available<='2021-01-01').all()
err={}
def check(k,a,b):
 e=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[k]=max(err.get(k,0),e);assert e<=1e-10,(k,e)
for (tag,h),g in C.groupby(['series','horizon']):
 dev=g[g.partition=='development'].sort_values('survey_quarter');assert len(dev)==28
 for recipe,values in [('spf',dev.spf),('persistence',dev.persistence),('blend_half',(dev.spf+dev.persistence)/2)]:
  d=D[(D.series==tag)&(D.horizon==h)&(D.recipe==recipe)].sort_values('survey_quarter')
  assert list(d.survey_quarter)==list(dev.survey_quarter);check('actual',d.actual_pp,dev.actual);check('direct',d.prediction_pp,values)
 if tag!='CPI':continue
 tr=g[(g.release_date<'2012-01-01')&(g.target_available<'2012-01-01')&(g.partition!='gap')];dv=dev[dev.fold=='D1'];assert len(tr)==47-h and len(dv)==12
 residual=tr.actual-tr.spf
 X=tr[['persistence','spf']].to_numpy();V=dv[['persistence','spf']].to_numpy();mean=X.mean(0);sd=X.std(0);X=(X-mean)/sd;V=(V-mean)/sd
 for recipe in ['spf_bias','ridge_direct','ridge_residual']:
  fit=F[(F.horizon==h)&(F.recipe==recipe)].iloc[0];assert fit.n_train==len(tr) and fit.n_dev==12
  if recipe=='spf_bias':mu=residual.mean();pred=dv.spf+mu
  else:
   y=(tr.actual if recipe=='ridge_direct' else residual).to_numpy();mu=y.mean();w=np.linalg.solve(X.T@X+len(tr)*.1*np.eye(2),X.T@(y-mu));q=P[(P.horizon==h)&(P.recipe==recipe)].sort_values('feature')
   assert list(q.feature)==['persistence','spf'];check('mean',q['mean'],mean);check('scale',q.scale,sd);check('weight',q.weight,w)
   check('kkt',fit.kkt_residual,np.max(np.abs(X.T@(X@w-(y-mu))/len(tr)+.1*w)))
   pred=mu+V@w+(dv.spf if recipe=='ridge_residual' else 0)
  check('intercept',fit.intercept,mu)
  d=D[(D.series==tag)&(D.horizon==h)&(D.recipe==recipe)].sort_values('survey_quarter');assert list(d.survey_quarter)==list(dv.survey_quarter);check('actual',d.actual_pp,dv.actual);check('hybrid',d.prediction_pp,pred)
rows=[];pairs=[]
for (tag,h),g in D.groupby(['series','horizon']):
 for fold in ['D1','D2','D3','ALL']:
  q=g if fold=='ALL' else g[g.fold==fold]
  for recipe,d in q.groupby('recipe'):
   if fold=='ALL' and recipe not in ['spf','persistence','blend_half']:continue
   e=d.prediction_pp-d.actual_pp;rows.append([tag,h,fold,recipe,len(d),abs(e).mean(),np.sqrt((e*e).mean()),e.mean()])
   if recipe=='spf':continue
   base=q[q.recipe=='spf'].set_index('survey_quarter');d=d.set_index('survey_quarter').sort_index();base=base.loc[d.index];assert np.array_equal(d.actual_pp,base.actual_pp)
   delta=(abs(d.prediction_pp-d.actual_pp)-abs(base.prediction_pp-base.actual_pp)).to_numpy()
   rng=np.random.default_rng(20261209);length=max(2,h+1);idx=[];offset=0
   for f,block in d.groupby('fold',sort=True):
    n=len(block);starts=rng.integers(0,n,size=(10000,(n+length-1)//length));idx.append(((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+offset);offset+=n
   ids=np.concatenate(idx,axis=1);lo,hi=np.quantile(delta[ids].mean(1),[.025,.975]);pairs.append([tag,h,fold,recipe,len(d),length,delta.mean(),lo,hi])
pd.DataFrame(rows,columns=['series','horizon','fold','recipe','n','mae_pp','rmse_pp','bias_pp']).to_csv(o/'metrics.csv',index=False,float_format='%.17g')
pd.DataFrame(pairs,columns=['series','horizon','fold','recipe','n','block_quarters','delta_vs_spf_pp','ci_low_pp','ci_high_pp']).to_csv(o/'paired.csv',index=False,float_format='%.17g')
assert len(rows)==135 and len(pairs)==95
print('PASS',len(D),len(F),len(P),len(rows),len(pairs),err)
