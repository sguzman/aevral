import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'pca':('c031-m01.zip','d3b85de204c8c76bf3177f0e495b3932bc933078036af1913a3acc1fc5df1317')}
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
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))]; cpi=['lag'+str(i) for i in range(2,14)];blocks={'cpi':sorted(cpi),'monthly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='M'),'quarterly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='Q'),'macro':sorted(macro),'combined':sorted(macro+cpi)};assert [len(x) for x in blocks.values()]==[12,318,532,850,862]
F,C,P,E,D,M,L,S,B=[rd('pca',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics','loadings','spectrum','factor-coefficients']];assert len(F)==240 and (F.status=='passed').all() and len(D)==6720 and len(M)==320 and len(E)==150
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
   if block=='cpi':continue
   # independent LAPACK symmetric eigensolution and right feature-space projection
   ev,u=np.linalg.eigh(X@X.T/n);ev=ev[::-1];u=u[:,::-1];ll=X.T@u[:,:8]/np.sqrt(n*ev[:8]);
   sl=sub(S);sl=sl[sl.block==block].sort_values('component');assert list(sl.component)==list(range(1,n+1));check('spectrum',sl.eigenvalue,ev,1e-8);counts['spectrum']+=len(sl)
   l=sub(L);l=l[l.block==block];assert not l.duplicated(['component','feature']).any();export=l.pivot(index='feature',columns='component',values='loading').reindex(kept).to_numpy();assert export.shape==(len(kept),8) and np.isfinite(export).all();counts['loadings']+=len(l)
   check('orthogonality',export.T@export,np.eye(8),1e-8);check('eigen_equation',X.T@(X@export)/n,export*ev[:8],1e-8)
   for j in range(8): assert export[np.argmax(abs(export[:,j])),j]>=0
   for k in [3,8]:
    r=block+f'_pca{k}_ridge01'; fit=sub(F);fit=fit[fit.recipe==r].iloc[0];assert fit.n_train==n and fit.n_features==len(kept) and fit.cutoff==cut and fit.k==k and fit['rank']==sum(ev>1e-10*max(1,ev[0])) and fit.sweeps<=40 and fit.eigen_residual<=1e-8 and fit.orthogonality<=1e-8 and fit.reconstruction_error<=1e-9
    check('variance',fit.variance_fraction,ev[:k].sum()/ev.sum());check('gap',fit.boundary_gap,ev[k-1]-ev[k],1e-8);assert bool(fit.near_boundary_tie)==(ev[k-1]-ev[k]<=1e-8*max(1,ev[0]));assert not fit.near_boundary_tie
    q=export[:,:k]; check('subspace',np.linalg.svd(ll[:,:k].T@q,compute_uv=False),np.ones(k),1e-8)
    T=X@q/np.sqrt(sl.eigenvalue.to_numpy()[:k]);Tv=V@q/np.sqrt(sl.eigenvalue.to_numpy()[:k]);check('factor_covariance',T.T@T/n,np.eye(k),1e-8)
    w=np.linalg.solve(T.T@T+n*.1*np.eye(k),T.T@yc); bb=sub(B);bb=bb[bb.recipe==r].sort_values('component');assert list(bb.component)==list(range(1,k+1));check('factor_weights',bb.weight,w,1e-9);counts['factor_weights']+=len(bb)
    beta=q@(w/np.sqrt(sl.eigenvalue.to_numpy()[:k]));co=sub(C);co=co[co.recipe==r].sort_values('feature');assert list(co.feature)==kept;check('weights',co.weight,beta,1e-9);counts['coefficients']+=len(co);check('intercept',fit.intercept,y.mean());grad=T.T@(T@w-yc)/n+.1*w;assert max(abs(grad))<=1e-8;counts['fits']+=1
    # Independently solve on LAPACK factors, so prediction parity is not just replay using exported loadings.
    A=X@ll[:,:k]/np.sqrt(ev[:k]);Av=V@ll[:,:k]/np.sqrt(ev[:k]);bw=np.linalg.solve(A.T@A+n*.1*np.eye(k),A.T@yc)
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,fit.intercept+Tv@w,1e-8);check('independent_prediction',pred.prediction_pp,y.mean()+Av@bw,1e-8);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M),'loadings':len(L),'spectrum':len(S),'factor_weights':len(B)}
print(dict(counts));print(dict(err));print('PASS')
