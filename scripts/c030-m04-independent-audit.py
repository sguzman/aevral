import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'m04':('c030-m04.zip','5f962780f6d7b411f82edad9d8a5885a49a608c287e0fb553d902ea818ad0c9e')}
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
F,C,P,E,D,M=[rd('m04',n+'.csv') for n in ['fits','coefficients','preprocessing','eligibility','development-predictions','development-metrics']];assert len(F)==120 and (F.status=='passed').all() and len(D)==3360 and len(M)==160 and len(E)==60
R,I=[rd('m04',n+'.csv') for n in ['feature-ranks','interaction-transforms']]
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
   # Match the Rust scalar accumulation order for exact ties and duplicate vectors.
   exact_means=[];exact_scales=[]
   for name in kept:
    vals=[float(v) for v in xx.loc[tr,name] if np.isfinite(v)]
    mu=sum(vals)/len(vals);sd=(sum((v-mu)**2 for v in vals)/n)**.5
    exact_means.append(mu);exact_scales.append(sd)
   X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-exact_means)/exact_scales);Vraw=(xx.loc[dev,kept].to_numpy()-exact_means)/exact_scales;V=np.nan_to_num(Vraw)
   ym=sum(map(float,y))/n;yc=y-ym
   scores=np.array([abs(sum(float(a)*float(b) for a,b in zip(X[:,j],yc))/n) for j in range(len(kept))]);order=sorted(range(len(kept)),key=lambda j:(-scores[j],kept[j])); rr=sub(R);rr=rr[rr.block==block].sort_values('rank');assert list(rr['rank'])==list(range(1,len(kept)+1));expected=order;order=[kept.index(name) for name in rr.feature];assert sorted(order)==list(range(len(kept)));check('rank_score',rr.score,scores[order]);assert list(rr.feature)==list(rr.sort_values(['score','feature'],ascending=[False,True]).feature);
   if expected!=order:
    counts['near_tie_groups']+=1;check('rank_position_score',scores[expected],scores[order],1e-13);counts['top32_set_discrepancies']+=int(set(expected[:32])!=set(order[:32]));counts['top8_set_discrepancies']+=int(set(expected[:8])!=set(order[:8]));
   assert list(rr.selected)==[j<32 for j in range(len(order))];counts['ranks']+=len(rr)
   sel=order[:32];top=sorted(sel[:8],key=lambda j:kept[j]);seen={tuple(X[:,j]) for j in sel};products=[];names=[kept[j] for j in sel];z=X[:,sel];v=V[:,sel];missing=np.isnan(Vraw[:,sel]).sum(1)
   for i,l in enumerate(top):
    for r in top[i+1:]:
     a=X[:,l]*X[:,r];mu=sum(map(float,a))/n;sd=(sum((float(t)-mu)**2 for t in a)/n)**.5;name=kept[l]+'*'+kept[r]
     if sd<=1e-12: status='constant'
     else:
      q=(a-mu)/sd;key=tuple(q);status='duplicate' if key in seen else 'kept'
      if status=='kept':seen.add(key);z=np.column_stack([z,q]);v=np.column_stack([v,(V[:,l]*V[:,r]-mu)/sd]);names.append(name)
     products.append((name,status,mu,sd))
   ii=sub(I);ii=ii[ii.block==block];assert list(ii.feature)==[r[0] for r in products] and list(ii.status)==[r[1] for r in products];check('product_mean',ii['mean'],[r[2] for r in products]);check('product_scale',ii.scale,[r[3] for r in products]);counts['products']+=len(ii)
   for tag,xx0,vv,nn in [('top32_ridge',z[:,:32],v[:,:32],names[:32]),('top32_interactions',z,v,names)]:
    r=block+'_'+tag; fit=sub(F);fit=fit[fit.recipe==r].iloc[0];co=sub(C);co=co[co.recipe==r];assert list(co.feature)==nn;w=co.weight.to_numpy();counts['coefficients']+=len(w);assert fit.n_train==n and fit.n_features==len(w) and fit.cutoff==cut and fit.nonzero==np.count_nonzero(w)
    beta=np.linalg.solve(xx0.T@xx0+n*np.eye(len(nn)),xx0.T@yc);check('weights',w,beta);check('intercept',fit.intercept,ym);grad=xx0.T@(xx0@w-yc)/n+w;check('kkt',fit.residual,np.max(abs(grad)));assert np.max(abs(grad))<=1e-8*(1+np.max(abs(xx0.T@yc/n)));counts['fits']+=1
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin')
    assert list(pred.origin)==list(lab.loc[(lab.target==t)&(lab.horizon==h)&(lab.partition=='development')&(lab.development_fold==f),'origin_et_month'].sort_values()) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,fit.intercept+vv@w);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
print('rank tie caveats', {k:counts.pop(k,0) for k in ['near_tie_groups','top32_set_discrepancies','top8_set_discrepancies']});assert counts=={'preprocessing':len(P),'eligibility':len(E),'coefficients':len(C),'fits':len(F),'predictions':len(D),'metrics':len(M),'ranks':len(R),'products':len(I)}
print(dict(counts));print(dict(err));print('PASS')
