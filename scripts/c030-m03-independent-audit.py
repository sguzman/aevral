import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'m03':('c030-m03.zip','1c6f48d334c8c480a67fe0c1a377b1fb5c6c10d904284bf30ded2b0a1032e45e')}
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
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))]; blocks={'quarterly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='Q'),'combined':sorted(macro+['lag'+str(i) for i in range(2,14)])};assert [len(x) for x in blocks.values()]==[532,862]
F,C,P,E,D,M=[rd('m03',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics']];assert len(F)==120 and (F.status=='passed').all() and len(D)==3360 and len(M)==160 and len(E)==60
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
   for tag in ['pls2','huber_ridge']:
    r=block+'_'+tag; fit=sub(F);fit=fit[fit.recipe==r].iloc[0];co=sub(C);co=co[co.recipe==r].sort_values('feature');assert list(co.feature)==kept;w=co.weight.to_numpy();counts['coefficients']+=len(w);assert fit.n_train==n and fit.n_features==len(w) and fit.cutoff==cut and fit.nonzero==np.count_nonzero(w)
    if tag=='pls2':
     A=X.copy(); b=yc.copy(); W=[]; L=[]; Q=[]; T=[]
     for j in range(2):
      v=A.T@b;v/=np.linalg.norm(v);t0=A@v; tt=t0@t0; l=A.T@t0/tt;q=b@t0/tt;A-=np.outer(t0,l);b-=t0*q;W.append(v);L.append(l);Q.append(q);T.append(t0)
     W=np.array(W).T;L=np.array(L).T;beta=W@np.linalg.solve(L.T@W,Q);check('pls_weights',w,beta);check('intercept',fit.intercept,y.mean());check('pls_reconstruction',X@w,np.array(T).T@Q);check('diagnostic',fit.diagnostic,max(t@t for t in T)/min(t@t for t in T));assert fit.iterations==2 and fit.residual<=1e-9;obj=np.mean((X@w-yc)**2)/2
    else:
     res=fit.intercept+X@w-y; psi=np.clip(res,-.1,.1);grad=max(abs(psi.mean()),np.max(abs(X.T@psi/n+w)));init=np.clip(y.mean()-y,-.1,.1);tol=1e-7*(1+max(abs(init.mean()),np.max(abs(X.T@init/n))));assert grad<=tol+1e-12 and 0<fit.iterations<=200;check('huber_gradient',grad,fit.residual);obj=np.mean(np.where(abs(res)<=.1,res**2/2,.1*(abs(res)-.05)))+w@w/2;assert fit.diagnostic>=1 and np.isfinite(fit.diagnostic)
    check('objective',obj,fit.objective);counts['fits']+=1
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,fit.intercept+V@w);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('PASS')
