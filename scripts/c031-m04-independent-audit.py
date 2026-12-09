import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'native':('c031-m04.zip','46a037a06490966efd05e749649079baa93e9e42e5008a7400126feb06ca2216')}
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
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))]; blocks={'macro':sorted(macro)};assert len(macro)==850
F,C,P,E,D,M,S,A=[rd('native',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics','series-eligibility','aggregation']];assert len(F)==120 and (F.status=='passed').all() and len(D)==3360 and len(M)==160 and len(E)==30
series=sorted(x.removesuffix('__chg_lag0') for x in macro if x.endswith('__chg_lag0'))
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
   chosen=[s for s in series if all(f'{s}__chg_lag{i}' in kept for i in range(4))];freq=[d.loc[s+'__chg_lag0','observation_frequency'] for s in chosen];nm=freq.count('M');nq=freq.count('Q');assert 23<=nm<=35 and nq==38
   ss=sub(S).sort_values('series');assert list(ss.series)==series and list(ss.status)==['kept' if s in chosen else 'incomplete' for s in series];assert list(ss.frequency)==[d.loc[s+'__chg_lag0','observation_frequency'] for s in series];counts['series']+=len(ss)
   idx=np.array([[kept.index(f'{s}__chg_lag{i}') for i in range(4)] for s in chosen]);miss=np.isnan(xx.loc[dev,kept].to_numpy()[:,idx]).sum((1,2))
   for shape,w0 in [('equal',np.ones(4)/4),('recency',np.array([8,4,2,1])/15)]:
    T=X[:,idx]@w0;Tv=V[:,idx]@w0;mu=T.mean(0);sd=T.std(0);assert np.all(sd>1e-12);T=(T-mu)/sd;Tv=(Tv-mu)/sd
    aa=sub(A);aa=aa[aa['shape']==shape].sort_values('series');assert list(aa.series)==chosen and list(aa.frequency)==freq;check('lag_weights',aa[['w0','w1','w2','w3']],np.tile(w0,(len(chosen),1)));check('aggregation_mean',aa['mean'],mu);check('aggregation_scale',aa.scale,sd);counts['aggregation']+=len(aa)
    for lam,tag in [(.1,'01'),(1.,'1')]:
     r=f'native_{shape}_ridge{tag}';fit=sub(F);fit=fit[fit.recipe==r].iloc[0];assert fit.n_train==n and fit.n_features==len(chosen) and fit.n_monthly==nm and fit.n_quarterly==nq and fit.cutoff==cut;w=np.linalg.solve(T.T@T+n*lam*np.eye(len(chosen)),T.T@yc);co=sub(C);co=co[co.recipe==r].sort_values('feature');assert list(co.feature)==chosen;check('coefficients',co.weight,w);check('intercept',fit.intercept,y.mean());assert np.max(abs(T.T@(T@w-yc)/n+lam*w))<1e-8 and fit.normal_residual<1e-8;counts['coefficients']+=len(co);counts['fits']+=1
     pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,miss);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,y.mean()+Tv@w);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M),'series':len(S),'aggregation':len(A)}
print(dict(counts));print(dict(err));print('PASS')
