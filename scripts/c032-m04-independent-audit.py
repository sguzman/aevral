import numpy as np,pandas as pd,zipfile,hashlib,pathlib,collections,math,sys
from functools import reduce
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'qa':('c032-m04.zip','df6bf392125ae2ce310bef6f8508f0c282783e589288250c6c47fee60e64c115')}
z={}
for k,(name,sha) in files.items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha;z[k]=zipfile.ZipFile(p/name)
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split();assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month');lab=rd('labels','b00/preassessment.csv');assert len(lab)==2428 and lab.partition.isin(['train','development','gap']).all() and (lab.target_available_et_date<='2021-01-01').all()
F,N,P,E,D,M,B,S,Q,QM=[rd('qa',n+'.csv') for n in ['fits','quantile-nodes','preprocessing','eligibility','development-predictions','development-metrics','basis','stages','quantile-predictions','quantile-metrics']];assert len(F)==180 and (F.status=='passed').all() and len(D)==5040 and len(M)==240 and len(E)==150
keys=['target','horizon','fold','recipe'];counts=collections.Counter();err=collections.defaultdict(float);ties=collections.Counter();qv=np.array([.1,.5,.9]);qnames=['q10','q50','q90'];kinds=['linear','hinge_m1','hinge_0','hinge_1']
def check(k,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[k]=max(err[k],v);assert v<=tol,(k,v)
def leaf(y):
 q=np.sort(y)[(len(y)*np.array([1,5,9])+9)//10-1];e=y[:,None]-q;return q,np.maximum(qv*e,(qv-1)*e).sum()
def best_split(X,y):
 n=len(y);order=np.argsort(y,kind='stable');ys=y[order];root=leaf(y)[1];best=-np.inf;bj=bt=None
 for j in range(X.shape[1]):
  x=X[:,j];sx=np.sort(x);ks=np.arange(20,n-19);ks=ks[sx[ks-1]<sx[ks]]
  if not len(ks):continue
  cuts=sx[ks-1];left=x[order][None,:]<=cuts[:,None];loss=np.zeros(len(ks))
  for mask,size in [(left,ks),(~left,n-ks)]:
   c=np.cumsum(mask,axis=1);s=np.cumsum(mask*ys,axis=1);tot=s[:,-1];rows=np.arange(len(size))
   for qi,qn in zip(qv,[1,5,9]):
    ix=np.argmax(c>=((size*qn+9)//10)[:,None],axis=1);a=ys[ix];below=c[rows,ix];subtotal=s[rows,ix];loss+=(1-qi)*(a*below-subtotal)+qi*(tot-subtotal-a*(size-below))
  gain=root-loss;i=np.argmax(gain)
  if gain[i]>best:best=float(gain[i]);bj=j;bt=cuts[i]
 return best,bj,bt
G={name:{k:v for k,v in a.groupby(keys)} for name,a in [('F',F),('N',N),('B',B),('S',S),('Q',Q),('D',D)]}
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month');xx=pd.concat([g[['lag'+str(i) for i in range(2,14)]],panel.loc[g.origin_et_month].set_axis(g.index)],axis=1)
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)&(g.partition!='gap');dev=(g.partition=='development')&(g.development_fold==f);n=int(sum(tr));assert n==nb-h and sum(dev)==nd
  y=g.loc[tr,'actual_pp'].to_numpy();yd=g.loc[dev,'actual_pp'].to_numpy()
  for block in ['cpi','combined']:
   pp=P[(P.target==t)&(P.horizon==h)&(P.fold==f)&(P.block==block)&(P.status=='kept')].sort_values('feature');kept=list(pp.feature);means=[];scales=[]
   for name in kept:
    v=xx.loc[tr,name].dropna().to_numpy();mu=seq(v)/len(v);sd=math.sqrt(seq((float(q)-mu)*(float(q)-mu) for q in v)/n);means.append(mu);scales.append(sd)
   check('mean',pp['mean'],means);check('scale',pp.scale,scales);X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-means)/scales);V=(xx.loc[dev,kept].to_numpy()-means)/scales;missing=np.isnan(V).sum(1);V=np.nan_to_num(V)
   def fitrow(r):
    key=(t,h,f,r);fit=G['F'][key].iloc[0];assert (fit.n_train,fit.n_features,fit.cutoff)==(n,len(kept),cut);return key,fit
   def forecast(key,pred):
    q=G['D'][key].sort_values('origin');assert list(q.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(q.missing_features,missing);check('actual',q.actual_pp,yd);check('point',q.prediction_pp,pred);counts['fits']+=1;counts['predictions']+=len(q)
   key,fit=fitrow(block+'_quantile_stump');nn=G['N'][key].sort_values('node');root=nn.iloc[0];qr,lr=leaf(y);check('root_quantile',root[qnames].to_numpy(float),qr,0);check('quantile_loss',root.loss,lr);check('fit_root_loss',fit.root_loss,lr);check('intercept',fit.intercept,qr[1]);assert root.n==n and fit.capacity==1
   best,bj,bt=best_split(X,y)
   if pd.isna(root.feature):
    assert len(nn)==1 and best<=1e-12*max(1,lr)+1e-12 and fit.actual_steps==0 and fit.active_terms==1;pred=np.tile(qr,(nd,1));loss=lr
   else:
    j=kept.index(root.feature);thr=root.threshold;assert np.any(X[:,j]==thr) and list(nn.node)==[0,1,2] and fit.actual_steps==1 and fit.active_terms==2
    ix=X[:,j]<=thr;assert min(ix.sum(),(~ix).sum())>=20;ql,ll=leaf(y[ix]);qq,rl=leaf(y[~ix]);loss=ll+rl;gain=lr-loss;check('quantile_gain',root.gain,gain);check('quantile_optimality',gain,best);assert gain>1e-12*max(1,lr)
    if j!=bj or thr!=bt:ties['quantile']+=1
    for row,qs,ls,num in [(nn.iloc[1],ql,ll,ix.sum()),(nn.iloc[2],qq,rl,(~ix).sum())]:
     assert row.n==num and pd.isna(row.feature);check('leaf_quantile',row[qnames].to_numpy(float),qs,0);check('quantile_loss',row.loss,ls)
    pred=np.where((V[:,j]<=thr)[:,None],ql,qq)
   check('fit_training_loss',fit.training_loss,loss);q=G['Q'][key].sort_values('origin');assert list(q.origin)==list(g.loc[dev,'origin_et_month']);check('actual',q.actual_pp,yd,0);check('quantiles',q[qnames],pred,0);check('baseline_quantiles',q[['baseline_'+v for v in qnames]],np.tile(qr,(nd,1)),0);assert np.all(np.diff(pred,axis=1)>=0);counts['quantile_nodes']+=len(nn);counts['quantile_predictions']+=len(q);forecast(key,pred[:,1])
   U=np.stack([X,np.maximum(X+1,0),np.maximum(X,0),np.maximum(X-1,0)],axis=2).reshape(n,-1);UV=np.stack([V,np.maximum(V+1,0),np.maximum(V,0),np.maximum(V-1,0)],axis=2).reshape(nd,-1);mu=U.mean(0);sd=U.std(0);ok=sd>1e-12;names=[(a,b) for a in kept for b in kinds];names=[a for a,k in zip(names,ok) if k]
   Z=(U[:,ok]-mu[ok])/sd[ok];ZV=(UV[:,ok]-mu[ok])/sd[ok];norm=(Z*Z).sum(0)
   for steps in [8,16]:
    key,fit=fitrow(f'{block}_additive_s{steps}');bb=G['B'][key].sort_values('basis');ss=G['S'][key].sort_values('stage');assert list(zip(bb.feature,bb.kind))==names and list(bb.basis)==list(range(len(names)));check('basis_mean',bb['mean'],mu[ok]);check('basis_scale',bb.scale,sd[ok]);counts['basis']+=len(bb);assert fit.capacity==steps and fit.actual_steps==len(ss)<=steps and fit.active_terms==ss.basis.nunique() and list(ss.stage)==list(range(1,len(ss)+1))
    check('intercept',fit.intercept,y.mean());res=y-fit.intercept;pred=np.full(nd,fit.intercept);prev=float(res@res);check('root_sse',fit.root_loss,prev)
    for row in ss.itertuples(index=False):
     dots=res@Z;gains=dots*dots/norm;j=int(row.basis);check('additive_gain',row.gain,gains[j]);check('additive_optimality',gains[j],gains.max());assert gains[j]>1e-12*max(1,prev);check('increment',row.increment,.5*dots[j]/norm[j]);ties['additive']+=int(j!=np.argmax(gains));res-=row.increment*Z[:,j];pred+=row.increment*ZV[:,j];loss=float(res@res);check('stage_sse',row.training_sse,loss);assert loss<=prev+1e-10*max(1,prev);prev=loss;counts['stages']+=1
    if len(ss)<steps:assert np.max((res@Z)**2/norm)<=1e-12*max(1,prev)+1e-12
    check('training_sse',fit.training_loss,prev);forecast(key,pred)
 print(t,h,dict(counts),flush=True)
for m in M.itertuples(index=False):
 d=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];d=d if m.fold=='ALL' else d[d.fold==m.fold];e=d.prediction_pp-d.actual_pp;assert len(e)==m.n and d.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
for m in QM.itertuples(index=False):
 d=Q[(Q.target==m.target)&(Q.horizon==m.horizon)&(Q.recipe==m.recipe)];d=d if m.fold=='ALL' else d[d.fold==m.fold];assert m.model in ['conditional','unconditional'];q=d[qnames if m.model=='conditional' else ['baseline_'+v for v in qnames]].to_numpy();y=d.actual_pp.to_numpy();e=y[:,None]-q;pin=np.maximum(qv*e,(qv-1)*e).mean(0);cov=((q[:,0]<=y)&(y<=q[:,2])).mean();width=(q[:,2]-q[:,0]).mean();cal=(y[:,None]<=q).mean(0);cross=(np.diff(q,axis=1)<0).any(1).sum();assert len(d)==m.n and cross==m.crossings==0;check('quantile_metrics',[*pin,cov,width,*cal],[m.pinball10,m.pinball50,m.pinball90,m.coverage80,m.width80,m.calibration10,m.calibration50,m.calibration90]);counts['quantile_metrics']+=1
assert counts=={'quantile_nodes':len(N),'quantile_predictions':len(Q),'fits':len(F),'predictions':len(D),'basis':len(B),'stages':len(S),'metrics':len(M),'quantile_metrics':len(QM)}
print(dict(counts));print(dict(err));print('ties',dict(ties));print('PASS')
