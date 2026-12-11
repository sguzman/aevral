"""C039 independent batch B reconstruction, never reads assessment labels."""
import numpy as np,pandas as pd,pathlib,sys,collections,math
from functools import reduce
p=pathlib.Path(sys.argv[1]);rd=lambda k,n:pd.read_csv(p/k/n,float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month')
lab=rd('b00','preassessment.csv');ev=rd('b00','assessment-features.csv')
assert len(lab)==2428 and len(ev)==598 and 'actual_pp' not in ev and (lab.target_available_et_date<='2021-01-01').all()
F,N,P,E,D,B,ST,CO,S,Q,QN=[rd('batch',n+'.csv') for n in ['fits','nodes','preprocessing','eligibility','assessment-predictions','basis','stages','coefficients','support','quantile-predictions','quantile-nodes']]
assert len(F)==len(E)==26 and (F.status=='passed').all() and len(D)==1561
dictionary=rd('panel','feature-dictionary.csv')
base_names=list(dictionary[~dictionary.series.isin(['PCPI','PCPIX','PPPI','PPPIX'])].feature)
ppi_names=list(dictionary[dictionary.series.isin(['PPPI','PPPIX'])].feature)
assert len(base_names)==850 and len(ppi_names)==10
monthly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='M')].feature)
quarterly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='Q')].feature)
cpi=['lag'+str(i) for i in range(2,14)]
blocks={'cpi':cpi,'monthly':monthly,'quarterly':quarterly,'macro':base_names,'combined':cpi+base_names,'cpi_ppi':cpi+ppi_names,'expanded':cpi+base_names+ppi_names}
counts=collections.Counter();err=collections.defaultdict(float);ties=collections.Counter();qv=np.array([.1,.5,.9]);qnames=['q10','q50','q90'];kinds=['linear','hinge_m1','hinge_0','hinge_1']
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
def sub(df,t,h,f,r):return df[(df.target==t)&(df.horizon==h)&(df.family==f)&(df.recipe==r)]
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
for fit in F.itertuples(index=False):
 t,h,f,r=fit.target,fit.horizon,fit.family,fit.recipe;cut='2021-01-01';assert fit.cutoff==cut
 tr=lab[(lab.target==t)&(lab.horizon==h)].sort_values('origin_et_month')
 dev=ev[(ev.target==t)&(ev.horizon==h)].sort_values('origin_et_month')
 block,tag=r.split('_',1);names=blocks[block]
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
 nd=len(dev)
 if f=='m03':
  co=sub(CO,t,h,f,r).sort_values('feature');assert list(co.feature)==kept
  w=co.weight.to_numpy();res=fit.intercept+X@w-y;psi=np.clip(res,-.1,.1)
  grad=max(abs(psi.mean()),np.max(abs(X.T@psi/n+w)));init=np.clip(y.mean()-y,-.1,.1)
  tol=1e-7*(1+max(abs(init.mean()),np.max(abs(X.T@init/n))));assert grad<=tol+1e-12
  check('huber_gradient',grad,fit.normal_residual);v=fit.intercept+V@w;counts['coefficients']+=len(co)
 elif f in ['t01','t03']:
  rounds=32 if f=='t03' else 1;eta=.05 if f=='t03' else 1.
  mu=fit.intercept if f=='t03' else 0.;check('initial_mean',mu,y.mean() if f=='t03' else 0.)
  train=np.full(n,mu);v=np.full(nd,mu);st=sub(ST,t,h,f,r).sort_values('stage')
  if f=='t03':assert list(st.stage)==list(range(33));check('stage_sse',st.training_sse.iloc[0],np.sum((y-train)**2));counts['stages']+=1
  trees=sub(N,t,h,f,r);assert set(trees.tree)==(set(range(1,33)) if f=='t03' else {0})
  for ri in (range(1,33) if f=='t03' else [0]):
   nn=list(trees[trees.tree==ri].sort_values('node').itertuples(index=False));res=y-train;tp=np.empty(n);visited=[]
   def walk(i,ids,parent,lev):
    node=nn[i];visited.append(i);assert node.node==i and node.depth==lev and node.n==len(ids) and (pd.isna(node.parent) if parent is None else node.parent==parent)
    yy=res[ids];m=yy.mean();sse=np.sum((yy-m)**2);check('node_mean',node.mean,m);check('node_sse',node.sse,sse);counts['nodes']+=1;best=-np.inf;bj=bt=None
    if lev<1 and len(ids)>=24:
     aa=X[ids];o=np.argsort(aa,axis=0,kind='stable');xs=np.take_along_axis(aa,o,axis=0);ys=yy[o]-m;k=np.arange(1,len(ids))[:,None];sums=np.cumsum(ys,axis=0)[:-1];total=ys.sum(0);gain=sums*sums/k+(total-sums)**2/(len(ids)-k);gain=np.where((k>=12)&(len(ids)-k>=12)&(xs[:-1]<xs[1:]),gain,-np.inf);bj,bk=np.unravel_index(np.argmax(gain.T),gain.T.shape);best=gain[bk,bj];bt=xs[bk,bj]
    if pd.isna(node.feature):
     assert best<=1e-12*max(1,sse)+1e-12 and pd.isna(node.left) and pd.isna(node.right);tp[ids]=node.mean;return
    j=nameidx[node.feature];thr=node.threshold;assert lev<1 and np.any(X[ids,j]==thr);li=ids[X[ids,j]<=thr];rr=ids[X[ids,j]>thr];assert min(len(li),len(rr))>=12
    gain=sse-np.sum((res[li]-res[li].mean())**2)-np.sum((res[rr]-res[rr].mean())**2);check('gain',node.gain,gain);check('optimality',gain,best);assert gain>1e-12*max(1,sse)
    ties['cart']+=int(j!=bj or thr!=bt);assert int(node.left)==i+1;walk(int(node.left),li,i,lev+1);walk(int(node.right),rr,i,lev+1)
   walk(0,np.arange(n),None,0);assert visited==list(range(len(nn)))
   def predict(row):
    i=0
    while not pd.isna(nn[i].feature):
     q=nn[i];i=int(q.left if row[nameidx[q.feature]]<=q.threshold else q.right)
    return nn[i].mean
   train+=eta*tp;v+=eta*np.array([predict(row) for row in V]);counts['trees']+=1
   if f=='t03':check('stage_sse',st.training_sse.iloc[ri],np.sum((y-train)**2));counts['stages']+=1
 elif tag=='quantile_stump':
  nn=sub(QN,t,h,f,r).sort_values('node');root=nn.iloc[0];qr,lr=leaf(y);check('root_quantile',root[qnames].to_numpy(float),qr,0);check('quantile_loss',root.loss,lr);check('intercept',fit.intercept,qr[1]);assert root.n==n
  best,bj,bt=best_split(X,y)
  if pd.isna(root.feature):
   assert len(nn)==1 and best<=1e-12*max(1,lr)+1e-12;pr=np.tile(qr,(nd,1))
  else:
   j=nameidx[root.feature];thr=root.threshold;assert np.any(X[:,j]==thr) and list(nn.node)==[0,1,2]
   ix=X[:,j]<=thr;assert min(ix.sum(),(~ix).sum())>=20;ql,ll=leaf(y[ix]);qq,rl=leaf(y[~ix]);gain=lr-ll-rl;check('quantile_gain',root.gain,gain);check('quantile_optimality',gain,best);assert gain>1e-12*max(1,lr);ties['quantile']+=int(j!=bj or thr!=bt)
   for row,qs,ls,num in [(nn.iloc[1],ql,ll,ix.sum()),(nn.iloc[2],qq,rl,(~ix).sum())]:
    assert row.n==num and pd.isna(row.feature);check('leaf_quantile',row[qnames].to_numpy(float),qs,0);check('quantile_loss',row.loss,ls)
   pr=np.where((V[:,j]<=thr)[:,None],ql,qq)
  q=sub(Q,t,h,f,r).sort_values('origin');assert list(q.origin)==list(dev.origin_et_month);check('quantiles',q[qnames],pr,0);check('unconditional_quantiles',q[['unconditional_'+z for z in qnames]],np.tile(qr,(nd,1)),0);assert np.all(np.diff(pr,axis=1)>=0);counts['quantile_nodes']+=len(nn);counts['quantile_predictions']+=len(q);v=pr[:,1]
 else:
  assert tag=='additive_s8'
  U=np.stack([X,np.maximum(X+1,0),np.maximum(X,0),np.maximum(X-1,0)],axis=2).reshape(n,-1);UV=np.stack([V,np.maximum(V+1,0),np.maximum(V,0),np.maximum(V-1,0)],axis=2).reshape(nd,-1);mu=U.mean(0);sd=U.std(0);ok=sd>1e-12;names=[(a,b) for a in kept for b in kinds];names=[a for a,k in zip(names,ok) if k]
  Z=(U[:,ok]-mu[ok])/sd[ok];ZV=(UV[:,ok]-mu[ok])/sd[ok];norm=(Z*Z).sum(0)
  bb=sub(B,t,h,f,r).sort_values('basis');ss=sub(ST,t,h,f,r).sort_values('stage');assert list(zip(bb.feature,bb.kind))==names and list(bb.basis)==list(range(len(names)));check('basis_mean',bb['mean'],mu[ok]);check('basis_scale',bb.scale,sd[ok]);counts['basis']+=len(bb);assert len(ss)<=8 and list(ss.stage)==list(range(1,len(ss)+1))
  check('intercept',fit.intercept,y.mean());res=y-fit.intercept;v=np.full(nd,fit.intercept);prev=float(res@res)
  for row in ss.itertuples(index=False):
   dots=res@Z;gains=dots*dots/norm;j=int(row.basis);check('additive_gain',row.gain,gains[j]);check('additive_optimality',gains[j],gains.max());assert gains[j]>1e-12*max(1,prev);check('increment',row.increment,.5*dots[j]/norm[j]);ties['additive']+=int(j!=np.argmax(gains));res-=row.increment*Z[:,j];v+=row.increment*ZV[:,j];loss=float(res@res);check('stage_sse',row.training_sse,loss);assert loss<=prev+1e-10*max(1,prev);prev=loss;counts['stages']+=1
  if len(ss)<8:assert np.max((res@Z)**2/norm)<=1e-12*max(1,prev)+1e-12
 check('prediction',pred.prediction_pp,v);counts['predictions']+=len(pred);counts['fits']+=1
assert counts['predictions']==len(D) and counts['preprocessing']==len(P) and counts['support']==len(S) and counts['eligibility']==len(E) and counts['nodes']==len(N) and counts['quantile_nodes']==len(QN) and counts['quantile_predictions']==len(Q) and counts['coefficients']==len(CO) and counts['basis']==len(B) and counts['stages']==len(ST) and counts['fits']==26
print(dict(counts));print(dict(err));print('numerical near ties',dict(ties));print('PASS')
