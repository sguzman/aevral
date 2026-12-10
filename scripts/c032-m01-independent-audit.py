import sys, zipfile, hashlib, pathlib, io, collections
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'cart':('c032-m01.zip','db21a7f0c0c2d1825d7032fbfee06b82012fb457f138e707cdc365d1696742e2')}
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
macro=[x for x in panel.columns if not x.startswith(('PCPI__','PCPIX__'))];cpi=['lag'+str(i) for i in range(2,14)];blocks={'cpi':sorted(cpi),'monthly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='M'),'quarterly':sorted(x for x in macro if d.loc[x,'observation_frequency']=='Q'),'macro':sorted(macro),'combined':sorted(macro+cpi)}
F,N,P,E,D,M=[rd('cart',n+'.csv') for n in ['fits','nodes','preprocessing','eligibility','development-predictions','development-metrics']];assert len(F)==180 and (F.status=='passed').all() and len(D)==5040 and len(M)==240 and len(E)==150
near_ties=0;route_ties=0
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
   if block not in ('cpi','quarterly','combined'):continue
   # Use exact serialized Rust means/scales for routing at observed-value thresholds;
   # independently reconstructed preprocessing checked above.
   from functools import reduce
   seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
   exact_means=[];exact_scales=[]
   for name in kept:
    vals=xx.loc[tr,name].dropna().to_numpy();mu=seq(vals)/len(vals);sd=(seq([(float(v)-mu)**2 for v in vals])/n)**.5;exact_means.append(mu);exact_scales.append(sd)
   X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-exact_means)/exact_scales);V=np.nan_to_num((xx.loc[dev,kept].to_numpy()-exact_means)/exact_scales)
   for depth in [1,3]:
    r=f'{block}_cart_d{depth}';fit=sub(F);fit=fit[fit.recipe==r].iloc[0];nn=sub(N);nn=nn[nn.recipe==r].set_index('node').sort_index();assert list(nn.index)==list(range(len(nn))) and fit.n_nodes==len(nn) and fit.n_train==n and fit.n_features==len(kept) and fit.cutoff==cut and fit.depth_limit==depth and fit.leaf_min==12
    visited=[];leaf_sse=[]
    def walk(i,ids,parent,lev):
     global near_ties
     node=nn.loc[i];visited.append(i);assert node.depth==lev and node.n==len(ids) and (pd.isna(node.parent) if parent is None else node.parent==parent);yy=y[ids];mu=yy.mean();sse=np.sum((yy-mu)**2);check('node_mean',node['mean'],mu);check('node_sse',node.sse,sse);counts['nodes']+=1
     best=-np.inf;best_j=None;best_thr=None;chosen_gain=None
     if lev<depth and len(ids)>=24:
      # Independent exhaustive vectorized squared-error gain via between-child means.
      a=X[ids];order=np.argsort(a,axis=0,kind='stable');xs=np.take_along_axis(a,order,axis=0);ys=yy[order]-mu;k=np.arange(1,len(ids))[:,None];sums=np.cumsum(ys,axis=0)[:-1];total=ys.sum(0);gain=sums*sums/k+(total-sums)**2/(len(ids)-k);valid=(k>=12)&(len(ids)-k>=12)&(xs[:-1]<xs[1:]);gain=np.where(valid,gain,-np.inf);ij=np.unravel_index(np.argmax(gain.T),gain.T.shape);best_j,best_k=ij;best=gain[best_k,best_j];best_thr=xs[best_k,best_j]
     if pd.isna(node.feature):
      assert best<=1e-12*max(1,sse)+1e-12 and pd.isna(node.left) and pd.isna(node.right);leaf_sse.append(sse);return
     j=kept.index(node.feature);thr=node.threshold;assert lev<depth and np.any(X[ids,j]==thr),(t,h,f,r,i,node.feature,thr,np.min(abs(X[ids,j]-thr)));li=ids[X[ids,j]<=thr];ri=ids[X[ids,j]>thr];assert len(li)>=12 and len(ri)>=12
     chosen_gain=sse-np.sum((y[li]-y[li].mean())**2)-np.sum((y[ri]-y[ri].mean())**2);check('gain',node.gain,chosen_gain);check('optimality',chosen_gain,best);assert chosen_gain>1e-12*max(1,sse)
     if j!=best_j or thr!=best_thr:near_ties+=1
     assert int(node.left)==i+1;walk(int(node.left),li,i,lev+1);walk(int(node.right),ri,i,lev+1)
    walk(0,np.arange(n),None,0);assert visited==list(nn.index) and len(leaf_sse)==fit.n_leaves and nn.depth.max()==fit.max_depth;check('root_sse',fit.root_sse,nn.loc[0].sse);check('training_sse',fit.training_sse,sum(leaf_sse));counts['fits']+=1
    def predict(v):
     i=0
     while not pd.isna(nn.loc[i,'feature']):
      node=nn.loc[i];i=int(node.left if v[kept.index(node.feature)]<=node.threshold else node.right)
     return nn.loc[i,'mean']
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,[predict(v) for v in V]);counts['predictions']+=len(pred)

for _,m in M.iterrows():
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'preprocessing':len(P),'eligibility':len(E),'nodes':len(N),'fits':len(F),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('near_ties',near_ties);print('PASS')
