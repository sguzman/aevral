import numpy as np,pandas as pd,zipfile,hashlib,pathlib,collections,math,sys
from functools import reduce
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'boost':('c032-m03.zip','63918504b4e509db327d53931a97f6e250c3ef93376be5a117b7c600267775e1')}
z={}
for k,(name,sha) in files.items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha;z[k]=zipfile.ZipFile(p/name)
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split();assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month');lab=rd('labels','b00/preassessment.csv');assert len(lab)==2428 and lab.partition.isin(['train','development','gap']).all() and (lab.target_available_et_date<='2021-01-01').all()
F,N,P,E,D,M,S=[rd('boost',n+'.csv') for n in ['fits','nodes','preprocessing','eligibility','development-predictions','development-metrics','stages']];assert len(F)==240 and (F.status=='passed').all() and len(D)==6720 and len(M)==320 and len(E)==150
counts=collections.Counter();err=collections.defaultdict(float);ties=0
keys=['target','horizon','fold','recipe'];ng={k:{int(i):list(v.sort_values('node').itertuples(index=False)) for i,v in q.groupby('round')} for k,q in N.groupby(keys)};sg={k:q.sort_values('round') for k,q in S.groupby(keys)};dg={k:q.sort_values('origin') for k,q in D.groupby(keys)}
def check(k,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[k]=max(err[k],v);assert v<=tol,(k,v)
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month');xx=pd.concat([g[['lag'+str(i) for i in range(2,14)]],panel.loc[g.origin_et_month].set_axis(g.index)],axis=1)
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)&(g.partition!='gap');dev=(g.partition=='development')&(g.development_fold==f);n=int(sum(tr));assert n==nb-h and sum(dev)==nd
  y=g.loc[tr,'actual_pp'].to_numpy();yd=g.loc[dev,'actual_pp'].to_numpy()
  for block in ['cpi','combined']:
   pp=P[(P.target==t)&(P.horizon==h)&(P.fold==f)&(P.block==block)&(P.status=='kept')].sort_values('feature');kept=list(pp.feature);ix={v:i for i,v in enumerate(kept)};means=[];scales=[]
   for name in kept:
    v=xx.loc[tr,name].dropna().to_numpy();m=seq(v)/len(v);s=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n);means.append(m);scales.append(s)
   check('mean',pp['mean'],means);check('scale',pp.scale,scales);X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-means)/scales);V=(xx.loc[dev,kept].to_numpy()-means)/scales;missing=np.isnan(V).sum(1);V=np.nan_to_num(V)
   for depth in [1,2]:
    for rounds,eta,tag in [(16,.1,'r16_e01'),(32,.05,'r32_e005')]:
     r=f'{block}_gb_d{depth}_{tag}';key=(t,h,f,r);fit=F[(F.target==t)&(F.horizon==h)&(F.fold==f)&(F.recipe==r)].iloc[0];assert (fit.n_train,fit.n_features,fit.cutoff,fit.depth_limit,fit.leaf_min,fit.rounds,fit.eta)==(n,len(kept),cut,depth,12,rounds,eta)
     check('intercept',fit.intercept,y.mean());train=np.full(n,fit.intercept);test=np.full(nd,fit.intercept);st=sg[key];assert list(st['round'])==list(range(rounds+1));check('stage_sse',st.training_sse.iloc[0],np.sum((y-train)**2));check('root_sse',fit.root_sse,st.training_sse.iloc[0]);counts['stages']+=1;nnodes=nleaves=0
     assert set(ng[key])==set(range(1,rounds+1))
     for ri in range(1,rounds+1):
      nn=ng[key][ri];res=y-train;tp=np.empty(n);seen=[]
      def walk(i,ids,parent,lev):
       global ties
       node=nn[i];seen.append(i);assert node.node==i and node.depth==lev and node.n==len(ids) and (pd.isna(node.parent) if parent is None else node.parent==parent);yy=res[ids];mu=yy.mean();sse=np.sum((yy-mu)**2);check('node_mean',node.mean,mu);check('node_sse',node.sse,sse);counts['nodes']+=1;best=-np.inf;bj=bt=None
       if lev<depth and len(ids)>=24:
        a=X[ids];o=np.argsort(a,axis=0,kind='stable');xs=np.take_along_axis(a,o,axis=0);ys=yy[o]-mu;k=np.arange(1,len(ids))[:,None];sums=np.cumsum(ys,axis=0)[:-1];total=ys.sum(0);gain=sums*sums/k+(total-sums)**2/(len(ids)-k);gain=np.where((k>=12)&(len(ids)-k>=12)&(xs[:-1]<xs[1:]),gain,-np.inf);bj,bk=np.unravel_index(np.argmax(gain.T),gain.T.shape);best=gain[bk,bj];bt=xs[bk,bj]
       if pd.isna(node.feature):
        assert best<=1e-12*max(1,sse)+1e-12 and pd.isna(node.left) and pd.isna(node.right);tp[ids]=node.mean;return
       j=ix[node.feature];thr=node.threshold;assert lev<depth and np.any(X[ids,j]==thr),(key,ri,i,thr);li=ids[X[ids,j]<=thr];rr=ids[X[ids,j]>thr];assert len(li)>=12 and len(rr)>=12
       gain=sse-np.sum((res[li]-res[li].mean())**2)-np.sum((res[rr]-res[rr].mean())**2);check('gain',node.gain,gain);check('optimality',gain,best);assert gain>1e-12*max(1,sse)
       if j!=bj or thr!=bt:ties+=1
       assert int(node.left)==i+1;walk(int(node.left),li,i,lev+1);walk(int(node.right),rr,i,lev+1)
      walk(0,np.arange(n),None,0);assert seen==list(range(len(nn)));nnodes+=len(nn);nleaves+=sum(pd.isna(v.feature) for v in nn)
      def pred(v):
       i=0
       while not pd.isna(nn[i].feature):
        q=nn[i];i=int(q.left if v[ix[q.feature]]<=q.threshold else q.right)
       return nn[i].mean
      train+=eta*tp;test+=eta*np.array([pred(v) for v in V]);loss=np.sum((y-train)**2);check('stage_sse',st.training_sse.iloc[ri],loss);assert loss<=st.training_sse.iloc[ri-1]+1e-10*max(1,st.training_sse.iloc[ri-1]);counts['trees']+=1;counts['stages']+=1
     assert (nnodes,nleaves)==(fit.n_nodes,fit.n_leaves);check('training_sse',fit.training_sse,np.sum((y-train)**2));q=dg[key];assert list(q.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(q.missing_features,missing);check('actual',q.actual_pp,yd);check('prediction',q.prediction_pp,test);counts['fits']+=1;counts['predictions']+=len(q)
for m in M.itertuples(index=False):
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'nodes':len(N),'trees':5760,'stages':len(S),'fits':len(F),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('near_ties',ties);print('PASS')
