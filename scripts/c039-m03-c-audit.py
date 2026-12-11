"""C039 independent batch C reconstruction, never reads assessment labels."""
import numpy as np,pandas as pd,pathlib,sys,collections,math
from functools import reduce
p=pathlib.Path(sys.argv[1]);rd=lambda k,n:pd.read_csv(p/k/n,float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month')
lab=rd('b00','preassessment.csv');ev=rd('b00','assessment-features.csv')
assert len(lab)==2428 and len(ev)==598 and 'actual_pp' not in ev and (lab.target_available_et_date<='2021-01-01').all()
F,P,E,D,ME,S=[rd('batch',n+'.csv') for n in ['fits','preprocessing','eligibility','assessment-predictions','model-evidence','support']]
assert len(F)==len(E)==10 and (F.status=='passed').all() and len(D)==594
dictionary=rd('panel','feature-dictionary.csv')
base_names=list(dictionary[~dictionary.series.isin(['PCPI','PCPIX','PPPI','PPPIX'])].feature)
ppi_names=list(dictionary[dictionary.series.isin(['PPPI','PPPIX'])].feature)
assert len(base_names)==850 and len(ppi_names)==10
monthly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='M')].feature)
quarterly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='Q')].feature)
cpi=['lag'+str(i) for i in range(2,14)]
blocks={'cpi':cpi,'monthly':monthly,'quarterly':quarterly,'macro':base_names,'combined':cpi+base_names,'cpi_ppi':cpi+ppi_names,'expanded':cpi+base_names+ppi_names}
counts=collections.Counter();err=collections.defaultdict(float)
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
def sub(df,t,h,f,r):return df[(df.target==t)&(df.horizon==h)&(df.family==f)&(df.recipe==r)]
for fit in F.itertuples(index=False):
 t,h,f,r=fit.target,fit.horizon,fit.family,fit.recipe;cut='2021-01-01';assert fit.cutoff==cut
 tr=lab[(lab.target==t)&(lab.horizon==h)].sort_values('origin_et_month')
 dev=ev[(ev.target==t)&(ev.horizon==h)].sort_values('origin_et_month')
 block='macro' if f=='f04' else 'quarterly';names=blocks[block]
 joint_train=lab[lab.horizon==h].pivot(index='origin_et_month',columns='target',values='lag2').reindex(columns=['PCPI_SA_FIRST_VINTAGE_MOM','PCPIX_SA_FIRST_VINTAGE_MOM'])
 joint_eval=ev[ev.horizon==h].pivot(index='origin_et_month',columns='target',values='lag2').reindex(columns=['PCPI_SA_FIRST_VINTAGE_MOM','PCPIX_SA_FIRST_VINTAGE_MOM'])
 if f=='f03':
  assert joint_train.loc[tr.origin_et_month].notna().all().all()
  dev=dev[joint_eval.loc[dev.origin_et_month].notna().all(axis=1).to_numpy()]
 n=len(tr);y=tr.actual_pp.to_numpy();assert n==fit.n_train
 pp=sub(P,t,h,f,r).sort_values('feature');assert list(pp.feature)==sorted(names)
 s=sub(S,t,h,f,r);assert list(s[s.role=='train'].origin)==list(tr.origin_et_month) and list(s[s.role=='eval'].origin)==list(dev.origin_et_month)
 assert list(s[s.role=='train'].available)==list(tr.target_available_et_date) and list(s[s.role=='eval'].available)==list(dev.target_available_et_date)
 counts['support']+=len(s)
 xx=pd.concat([tr[cpi],panel.loc[tr.origin_et_month].set_axis(tr.index)],axis=1)
 vv=pd.concat([dev[cpi],panel.loc[dev.origin_et_month].set_axis(dev.index)],axis=1)
 seen=set();kept=[];means=[];scales=[]
 for row in pp.itertuples(index=False):
  a=xx[row.feature].to_numpy();v=a[np.isfinite(a)];k=len(v);assert k==row.finite
  if k<24 or 4*k<n:decision='coverage'
  else:
   m=seq(v)/k;sd=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n)
   if sd<=1e-12:decision='constant'
   else:
    key=tuple(None if np.isnan(q) else float(q) for q in a);decision='duplicate' if key in seen else 'kept';seen.add(key)
  assert row.status==decision,(t,h,f,r,row.feature,row.status,decision);counts['preprocessing']+=1
  if decision=='kept':check('mean',row.mean,m);check('scale',row.scale,sd);kept.append(row.feature);means.append(m);scales.append(sd)
 ee=sub(E,t,h,f,r).iloc[0];assert (ee.n_train,ee.n_eval,ee.candidate,ee.kept)==(n,len(dev),len(names),len(kept))
 counts['eligibility']+=1
 X=np.nan_to_num((xx[kept].to_numpy()-means)/scales);V=np.nan_to_num((vv[kept].to_numpy()-means)/scales);nameidx={v:i for i,v in enumerate(kept)};pdim=len(kept);assert pdim==fit.n_features
 pred=sub(D,t,h,f,r).sort_values('origin_et_month');assert list(pred.origin_et_month)==list(dev.origin_et_month)
 evidence=sub(ME,t,h,f,r);assert not evidence.duplicated(['kind','index','key']).any()
 lookup={(v.kind,int(v.index),str(v.key)):float(v.value) for v in evidence.itertuples(index=False)}
 used=set()
 def val(kind,i,k):
  k=(kind,i,str(k));used.add(k);return lookup[k]
 def ridge(x,y,l):
  mu=y.mean();w=np.linalg.solve(x.T@x+len(x)*l*np.eye(x.shape[1]),x.T@(y-mu));return mu,w
 def pc(k,kind='loading'):
  # LAPACK covariance eigensystem; sign aligned with saved loadings.
  e,u=np.linalg.eigh(X.T@X/n);idx=np.argsort(e)[::-1][:k];eig=e[idx];load=u[:,idx].T
  for i in range(k):
   saved=np.array([val(kind,i,c) for c in kept]);se=val('eigenvalue',i,'value')
   check('PCA_eigenvalue',se,eig[i],1e-8)
   check('PCA_eigen_residual',X.T@(X@saved)/n,se*saved,1e-7)
   if saved@load[i]<0:load[i]*=-1
   check('PCA_loading',saved,load[i],1e-7)
  return eig,load
 if f=='f01':
  eig,load=pc(8);xt=X@load[:3].T/np.sqrt(eig[:3]);xv=V@load[:3].T/np.sqrt(eig[:3]);mu,w=ridge(xt,y,.1)
  check('PCA_ridge_intercept',val('ridge',0,'intercept'),mu);check('PCA_ridge_weights',[val('ridge',i,'weight') for i in range(3)],w,1e-8)
  v=mu+xv@w
 elif f=='f03':
  xt=joint_train.loc[tr.origin_et_month].to_numpy();xv=joint_eval.loc[dev.origin_et_month].to_numpy()
  aug=r=='favar5_01';assert aug or r=='bvar2_1'
  if aug:
   eig,load=pc(3);xt=np.column_stack([xt,X@load.T/np.sqrt(eig)]);xv=np.column_stack([xv,V@load.T/np.sqrt(eig)])
  m=xt.mean(0);sd=xt.std(0);z=(xt-m)/sd;zv=(xv-m)/sd
  months=pd.PeriodIndex(tr.origin_et_month,freq='M').asi8;pairs=np.flatnonzero(np.diff(months)==1)+1;assert len(pairs)>=24
  x=z[pairs-1];y2=z[pairs];xm=x.mean(0);x=x-xm
  w=np.linalg.solve(x.T@x+len(x)*(.1 if aug else 1.)*np.eye(x.shape[1]),x.T@(y2-y2.mean(0))).T;b=y2.mean(0)-w@xm
  for j in range(len(m)):
   check('VAR_scaling',[val('var',j,'mean'),val('var',j,'scale'),val('var',j,'intercept')],[m[j],sd[j],b[j]],1e-8)
   check('VAR_transition',[val('transition',j,i) for i in range(len(m))],w[j],1e-8)
  for _ in range(h+1):zv=zv@w.T+b
  k=0 if t=='PCPI_SA_FIRST_VINTAGE_MOM' else 1;v=m[k]+sd[k]*zv[:,k]
 elif f=='f04':
  series=sorted(c.removesuffix('__chg_lag0') for c in kept if c.endswith('__chg_lag0') and all(c.removesuffix('__chg_lag0')+'__chg_lag'+str(j) in kept for j in range(4)))
  idx=np.array([[kept.index(k+'__chg_lag'+str(j)) for j in range(4)] for k in series]);xt=X[:,idx].mean(2);xv=V[:,idx].mean(2)
  mu=xt.mean(0);sd=xt.std(0);assert np.all(sd>1e-12);xt=(xt-mu)/sd;xv=(xv-mu)/sd;b,w=ridge(xt,y,1.)
  check('native_intercept',val('ridge',0,'intercept'),b)
  for i,k in enumerate(series):check('native_aggregate',[val('aggregate',i,k+'_mean'),val('aggregate',i,k+'_scale'),val('aggregate',i,k+'_weight')],[mu[i],sd[i],w[i]])
  v=b+xv@w
 else:
  assert f=='f02';scale=.25 if r.endswith('q025') else 1.
  H=np.array([[val('observation',j,c) for j in range(3)] for c in kept]);eig=np.sum(H*H,axis=0);load=(H/np.sqrt(eig)).T
  e,u=np.linalg.eigh(X.T@X/n);idx=np.argsort(e)[::-1][:3];check('DFM_eigenvalues',eig,e[idx],1e-8)
  for j in range(3):
   q=u[:,idx[j]];q=q if q@load[j]>=0 else -q;check('DFM_loading',q,load[j],1e-7)
  fs=X@load.T/np.sqrt(eig)
  months=pd.PeriodIndex(tr.origin_et_month,freq='M').asi8;pairs=np.flatnonzero(np.diff(months)==1)+1
  a=np.clip(np.sum(fs[pairs-1]*fs[pairs],axis=0)/np.sum(fs[pairs-1]**2,axis=0),-.98,.98);q=np.maximum(.01,np.mean((fs[pairs]-a*fs[pairs-1])**2,axis=0))
  raw=(xx[kept].to_numpy()-means)/scales;rv=np.maximum(.1,np.nanmean((raw-fs@H.T)**2,axis=0))
  check('DFM_transition',[val('transition',j,'a') for j in range(3)],a,1e-8);check('DFM_Q',[val('transition',j,'q') for j in range(3)],q,1e-8);check('DFM_R',[val('observation_r',0,c) for c in kept],rv,1e-8)
  # Independent dense linear algebra sequential scalar observed-only Kalman filter.
  aa=np.array([val('transition',j,'a') for j in range(3)]);qq=np.array([val('transition',j,'q') for j in range(3)]);rv=np.array([val('observation_r',0,c) for c in kept])
  m=np.zeros(3);cov=np.diag(qq*scale/(1-aa*aa));states={};allz=(panel[kept].loc[:dev.origin_et_month.iloc[-1]].to_numpy()-means)/scales
  for date,row in zip(panel.loc[:dev.origin_et_month.iloc[-1]].index,allz):
   m=aa*m;cov=aa[:,None]*cov*aa[None,:]+np.diag(qq*scale)
   observed=np.flatnonzero(np.isfinite(row));assert val('observed',0,date)==len(observed)
   for i in observed:
    ph=cov@H[i];gain=ph/(H[i]@ph+rv[i]);m=m+gain*(row[i]-H[i]@m);J=np.eye(3)-np.outer(gain,H[i]);cov=J@cov@J.T+rv[i]*np.outer(gain,gain);cov=(cov+cov.T)/2
   check('DFM_state',[val('state',i,date) for i in range(3)],m,1e-8)
   for i in range(3):
    for j in range(i,3):check('DFM_covariance',val('covariance',i,date+'_'+str(j)),cov[i,j],1e-8)
   states[date]=m.copy()
  xt=np.array([states[o] for o in tr.origin_et_month]);xv=np.array([states[o] for o in dev.origin_et_month]);mu=xt.mean(0);sd=xt.std(0)
  b,w=ridge((xt-mu)/sd,y,.1)
  check('DFM_ridge_intercept',val('ridge',0,'intercept'),b,1e-8)
  for j in range(3):check('DFM_ridge',[val('ridge',j,'mean'),val('ridge',j,'scale'),val('ridge',j,'weight')],[mu[j],sd[j],w[j]],1e-8)
  v=b+(xv-mu)/sd@w
 check('prediction',pred.prediction_pp,v,1e-8);assert used==set(lookup),(f,len(used),len(lookup))
 counts['model_evidence']+=len(lookup);counts['predictions']+=len(pred);counts['fits']+=1;counts[f]+=1
assert counts['fits']==10 and counts['predictions']==594 and counts['preprocessing']==len(P) and counts['support']==len(S) and counts['eligibility']==len(E) and counts['model_evidence']==len(ME)
print(dict(counts));print(dict(err));print('PASS')
