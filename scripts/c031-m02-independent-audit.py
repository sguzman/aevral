import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'dfm':('c031-m02.zip','a2b50e8ce7339d307c28fdd99c7fca2358f7fbcb0523e5b5f03a2bc59c4818d7')}
z={}
for k,(name,sha) in files.items():
 b=(p/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha;z[k]=zipfile.ZipFile(io.BytesIO(b))
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split(); assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
 def dummy(): pass
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month'); d=rd('panel','feature-dictionary.csv').set_index('feature'); lab=rd('labels','b00/preassessment.csv'); assert len(lab)==2428 and lab.partition.isin(['train','development','gap']).all() and (lab.target_available_et_date<='2021-01-01').all()
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))]; blocks={f:sorted(x for x in macro if d.loc[x,'observation_frequency']==q) for f,q in [('monthly','M'),('quarterly','Q')]};assert [len(x) for x in blocks.values()]==[318,532]
F,C,P,E,D,M,A,H,S,B=[rd('dfm',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics','transition','observation','states','factor-scaling']];assert len(F)==120 and (F.status=='passed').all() and len(D)==3360 and len(M)==160 and len(E)==60
keys=['target','horizon','fold']; counts=collections.Counter(); err=collections.defaultdict(float)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month'); xx=g[['lag'+str(i) for i in range(2,14)]].copy(); xx=pd.concat([xx,panel.loc[g.origin_et_month,macro].set_axis(g.index)],axis=1)
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)&(g.partition!='gap');dev=(g.partition=='development')&(g.development_fold==f); n=sum(tr);assert n==nb-h and sum(dev)==nd
  y=g.loc[tr,'actual_pp'].to_numpy(); yd=g.loc[dev,'actual_pp'].to_numpy(); yc=y-y.mean()
  def sub(df):return df[(df.target==t)&(df.horizon==h)&(df.fold==f)]
  for block,names in blocks.items():
   seen=set(); kept=[];means=[];scales=[];dec=[]
   for name in names:
    a=xx.loc[tr,name].to_numpy(); v=a[np.isfinite(a)];k=len(v);m=s=np.nan
    if k<24 or k*4<n:status='coverage'
    else:
     m=v.mean();s=np.sqrt(np.sum((v-m)**2)/n); key=tuple(None if np.isnan(q) else float(q) for q in a)
     if s<=1e-12:status='constant'
     elif key in seen:status='duplicate'
     else:status='kept';seen.add(key);kept.append(name);means.append(m);scales.append(s)
    dec.append((name,status,k,m if status=='kept' else np.nan,s if status=='kept' else np.nan))
   pp=sub(P);pp=pp[pp.block==block].sort_values('feature'); expected=pd.DataFrame(dec,columns=['feature','status','finite','mean','scale']);assert list(pp.feature)==names and list(pp.status)==list(expected.status) and list(pp.finite)==list(expected.finite); mask=pp.status=='kept';check('mean',pp.loc[mask,'mean'],means);check('scale',pp.loc[mask,'scale'],scales);counts['preprocessing']+=len(pp)
   e=sub(E);e=e[e.block==block].iloc[0];cc=collections.Counter(x[1] for x in dec);assert list(e[['n_train','n_dev','candidate','kept','coverage_dropped','constant_dropped','duplicate_dropped']])==[n,nd,len(names),len(kept),cc['coverage'],cc['constant'],cc['duplicate']];counts['eligibility']+=1
   X=(xx.loc[tr,kept].to_numpy()-means)/scales; V=(xx.loc[dev,kept].to_numpy()-means)/scales; missing=np.isnan(V).sum(1);X=np.nan_to_num(X);V=np.nan_to_num(V)
   raw=(xx.loc[tr,kept].to_numpy()-means)/scales
   ev,u=np.linalg.eigh(X@X.T/n);ev=ev[::-1];u=u[:,::-1];ll=X.T@u[:,:3]/np.sqrt(n*ev[:3]);ll*=np.sign(ll[np.argmax(abs(ll),axis=0),np.arange(3)])
   scores=X@ll/np.sqrt(ev[:3]);hh=ll*np.sqrt(ev[:3]);rr=np.maximum(.1,np.nanmean((raw-scores@hh.T)**2,axis=0))
   months=pd.PeriodIndex(g.loc[tr,'origin_et_month'],freq='M').asi8; pairs=np.diff(months)==1;assert sum(pairs)>=24
   past=scores[:-1][pairs];future=scores[1:][pairs];aa=np.clip(np.sum(past*future,axis=0)/np.sum(past**2,axis=0),-.98,.98);qq=np.maximum(.01,np.mean((future-past*aa)**2,axis=0))
   ar=sub(A);ar=ar[ar.block==block].sort_values('factor');assert list(ar.factor)==[1,2,3] and (ar.pairs==sum(pairs)).all();check('transition',ar.a,aa,1e-9);check('process_noise',ar.q_base,qq,1e-9);counts['transition']+=len(ar)
   ob=sub(H);ob=ob[ob.block==block].sort_values('feature');assert list(ob.feature)==kept;check('observation_loadings',ob[['h1','h2','h3']],hh,1e-8);check('observation_noise',ob.r,rr,1e-9);counts['observation']+=len(ob)
   # Independent information-form simultaneous measurement update, not scalar Joseph updates.
   hist=panel.loc[:g.loc[dev,'origin_et_month'].max(),kept];assert np.all(np.diff(pd.PeriodIndex(hist.index,freq='M').asi8)==1)
   observations=(hist.to_numpy()-means)/scales
   for scale,tag in [(.25,'025'),(1.,'1')]:
    r=block+'_dfm3_q'+tag; fit=sub(F);fit=fit[fit.recipe==r].iloc[0];assert fit.n_train==n and fit.n_features==len(kept) and fit.cutoff==cut and fit.transition_pairs==sum(pairs) and fit.filtered_origins==len(hist)
    ss=sub(S);ss=ss[ss.recipe==r].sort_values('origin');assert list(ss.origin)==list(hist.index);mu=np.zeros(3);cov=np.diag(qq*scale/(1-aa**2));ms=[];cs=[]
    for obs in observations:
     mu=aa*mu;cov=cov*aa[:,None]*aa[None,:]+np.diag(qq*scale);mask=np.isfinite(obs);h0=hh[mask];r0=rr[mask];prior=np.linalg.inv(cov);precision=prior+(h0.T/r0)@h0;post=np.linalg.inv(precision);mu=post@(prior@mu+h0.T@(obs[mask]/r0));cov=post;assert np.linalg.eigvalsh(cov).min()>0;ms.append(mu);cs.append(cov[np.triu_indices(3)])
    assert np.array_equal(ss.n_observed,np.isfinite(observations).sum(1));check('states',ss[['f1','f2','f3']],ms,1e-8);check('covariance',ss[['p11','p12','p13','p22','p23','p33']],cs,1e-8);counts['states']+=len(ss)
    frame=pd.DataFrame(ms,index=hist.index);T=frame.loc[g.loc[tr,'origin_et_month']].to_numpy();Tv=frame.loc[g.loc[dev,'origin_et_month']].to_numpy();mu=T.mean(0);sd=T.std(0);bb=sub(B);bb=bb[bb.recipe==r].sort_values('factor');assert list(bb.factor)==[1,2,3];check('factor_mean',bb['mean'],mu,1e-8);check('factor_scale',bb.scale,sd,1e-8);counts['scaling']+=len(bb);T=(T-mu)/sd;Tv=(Tv-mu)/sd
    w=np.linalg.solve(T.T@T+n*.1*np.eye(3),T.T@yc);co=sub(C);co=co[co.recipe==r].sort_values('feature');assert list(co.feature)==['factor1','factor2','factor3'];check('weights',co.weight,w,1e-8);counts['coefficients']+=len(co);check('intercept',fit.intercept,y.mean());assert fit.normal_residual<=1e-8;counts['fits']+=1
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,y.mean()+Tv@w,1e-8);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M),'transition':len(A),'observation':len(H),'states':len(S),'scaling':len(B)}
print(dict(counts));print(dict(err));print('PASS')
