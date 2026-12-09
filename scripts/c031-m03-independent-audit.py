import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'var':('c031-m03.zip','f0834e60e68e77bf82e850de4f48039de88b24780f65899c797df24431acd446')}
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
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))]; blocks={'quarterly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='Q')};assert len(blocks['quarterly'])==532
F,C,P,E,D,M,L,B=[rd('var',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics','loadings','state-scaling']];assert len(F)==120 and (F.status=='passed').all() and len(D)==3360 and len(M)==160 and len(E)==30
targets=['PCPI_SA_FIRST_VINTAGE_MOM','PCPIX_SA_FIRST_VINTAGE_MOM'];base=lab[lab.horizon==1].pivot(index='origin_et_month',columns='target',values='lag2')[targets];assert base.shape==(251,2) and base.notna().all().all()
for t in targets:
 g=lab[(lab.target==t)&(lab.horizon==1)].set_index('origin_et_month');ix=pd.PeriodIndex(g.index,freq='M');prior=g.reindex((ix-2).astype(str));mask=prior.actual_pp.notna().to_numpy();assert sum(mask)==249;assert np.max(abs(g.lag2.to_numpy()[mask]-prior.actual_pp.to_numpy()[mask]))<1e-10;assert np.all(prior.target_available_et_date.to_numpy()[mask]<=np.array(g.index+'-01')[mask])
assert np.all(pd.PeriodIndex(lab.reference_month,freq='M').asi8==pd.PeriodIndex(lab.origin_et_month,freq='M').asi8+lab.horizon-1)
for t in targets:
 g=lab[lab.target==t];assert np.max(abs(g.lag2.to_numpy()-base.loc[g.origin_et_month,t].to_numpy()))<1e-10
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
   ev,u=np.linalg.eigh(X@X.T/n);ev=ev[::-1];u=u[:,::-1];ll=X.T@u[:,:3]/np.sqrt(n*ev[:3]);ll*=np.sign(ll[np.argmax(abs(ll),axis=0),np.arange(3)])
   l=sub(L);assert not l.duplicated(['component','feature']).any();q=l.pivot(index='feature',columns='component',values='loading').reindex(kept).to_numpy();check('loadings',q,ll,1e-8);check('eigenvalues',l.groupby('component').eigenvalue.first(),ev[:3],1e-8);counts['loadings']+=len(l)
   months=pd.PeriodIndex(g.loc[tr,'origin_et_month'],freq='M').asi8;pairs=np.diff(months)==1;assert sum(pairs)>=24
   for aug,lam,r in [(False,.1,'bvar2_01'),(False,1.,'bvar2_1'),(True,.1,'favar5_01'),(True,1.,'favar5_1')]:
    T=base.loc[g.loc[tr,'origin_et_month']].to_numpy();Tv=base.loc[g.loc[dev,'origin_et_month']].to_numpy();names0=['headline_lag2','core_lag2']
    if aug:T=np.column_stack([T,X@ll/np.sqrt(ev[:3])]);Tv=np.column_stack([Tv,V@ll/np.sqrt(ev[:3])]);names0+=['factor1','factor2','factor3']
    mu=T.mean(0);sd=T.std(0);Z=(T-mu)/sd;Zv=(Tv-mu)/sd;dim=len(mu);npairs=sum(pairs);xp=Z[:-1][pairs];yp=Z[1:][pairs];xc=xp-xp.mean(0);yc0=yp-yp.mean(0);w=np.linalg.solve(xc.T@xc+npairs*lam*np.eye(dim),xc.T@yc0).T;inter=yp.mean(0)-w@xp.mean(0)
    bb=sub(B);bb=bb[bb.recipe==r].set_index('state').loc[names0];check('means',bb['mean'],mu,1e-8);check('scales',bb.scale,sd,1e-8);counts['scaling']+=len(bb)
    co=sub(C);co=co[co.recipe==r].pivot(index='response',columns='predictor',values='weight').loc[names0,['intercept']+names0];check('intercept',co.intercept,inter,1e-8);check('transition',co[names0],w,1e-8);counts['coefficients']+=co.size
    fit=sub(F);fit=fit[fit.recipe==r].iloc[0];assert fit.n_train==n and fit.n_features==dim and fit.pairs==npairs and fit.steps==h+1 and fit.cutoff==cut;check('norm_bound',fit.norm_bound,np.max(np.sum(abs(w),axis=1)));assert fit.normal_residual<1e-8;counts['fits']+=1
    for _ in range(h+1):Zv=Zv@w.T+inter;assert np.isfinite(Zv).all() and np.max(abs(Zv))<1e6
    j=targets.index(t);pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing if aug else np.zeros(nd));check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,mu[j]+sd[j]*Zv[:,j],1e-8);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M),'loadings':len(L),'scaling':len(B)}
print(dict(counts));print(dict(err));print('PASS')
