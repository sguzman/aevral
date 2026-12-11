"""C039 independent batch A reconstruction, never reads assessment labels."""
import numpy as np,pandas as pd,pathlib,sys,collections,math
from functools import reduce
p=pathlib.Path(sys.argv[1]);rd=lambda k,n:pd.read_csv(p/k/n,float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month')
lab=rd('b00','preassessment.csv');ev=rd('b00','assessment-features.csv')
assert len(lab)==2428 and len(ev)==598 and 'actual_pp' not in ev and (lab.target_available_et_date<='2021-01-01').all()
F,N,P,E,D,B,C,CO,S=[rd('batch',n+'.csv') for n in ['fits','nodes','preprocessing','eligibility','assessment-predictions','draws','candidates','coefficients','support']]
assert len(F)==len(E)==78 and (F.status=='passed').all() and len(D)==4650
dictionary=rd('panel','feature-dictionary.csv')
base_names=list(dictionary[~dictionary.series.isin(['PCPI','PCPIX','PPPI','PPPIX'])].feature)
ppi_names=list(dictionary[dictionary.series.isin(['PPPI','PPPIX'])].feature)
assert len(base_names)==850 and len(ppi_names)==10
monthly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='M')].feature)
quarterly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='Q')].feature)
cpi=['lag'+str(i) for i in range(2,14)]
blocks={'cpi':cpi,'monthly':monthly,'quarterly':quarterly,'macro':base_names,'combined':cpi+base_names,'cpi_ppi':cpi+ppi_names,'expanded':cpi+base_names+ppi_names}
mask64=(1<<64)-1
class RNG:
 def __init__(self,seed):self.s=int(seed)
 def next(self):
  self.s=(self.s+0x9e3779b97f4a7c15)&mask64;z=self.s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask64;z=((z^(z>>27))*0x94d049bb133111eb)&mask64;return z^(z>>31)
 def index(self,n):return self.next()%n

keys=['target','horizon','family','recipe','tree'];ng={k:list(v.sort_values('node').itertuples(index=False)) for k,v in N.groupby(keys,sort=False)};cg={}
for k,v in C.groupby(keys,sort=False):
 cc=collections.defaultdict(list)
 for c in v.itertuples(index=False):cc[c.node].append(c)
 cg[k]=cc
bg={tuple(getattr(v,k) for k in keys):v for v in B.itertuples(index=False)};counts=collections.Counter();err=collections.defaultdict(float);near_ties=0
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
def sub(df,t,h,f,r):return df[(df.target==t)&(df.horizon==h)&(df.family==f)&(df.recipe==r)]
for fit in F.itertuples(index=False):
 t,h,f,r=fit.target,fit.horizon,fit.family,fit.recipe;cut='2021-01-01';assert fit.cutoff==cut
 tr=lab[(lab.target==t)&(lab.horizon==h)].sort_values('origin_et_month')
 dev=ev[(ev.target==t)&(ev.horizon==h)].sort_values('origin_et_month')
 if r=='intercept':names=[]
 else:
  block,tag=r.rsplit('_',1) if '_ridge' in r else r.rsplit('_',2)[::2]
  if '_ridge' not in r:block,kind,seed=r.rsplit('_',2);seed=int(seed[1:])
  if '_w' in block:
   block,w=block.rsplit('_w',1);start=pd.Period('2021-01',freq='M')-int(w);tr=tr[tr.origin_et_month>=str(start)]
  names=blocks[block]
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
   m=seq(v)/k;sd=math.sqrt(seq((float(q)-m)**2 for q in v)/n)
   if sd<=1e-12:decision='constant'
   else:
    key=tuple(None if np.isnan(q) else float(q) for q in a);decision='duplicate' if key in seen else 'kept';seen.add(key)
  assert row.status==decision,(t,h,f,r,row.feature,row.status,decision);counts['preprocessing']+=1
  if decision=='kept':check('mean',row.mean,m);check('scale',row.scale,sd);kept.append(row.feature);means.append(m);scales.append(sd)
 ee=sub(E,t,h,f,r).iloc[0];assert (ee.n_train,ee.n_eval,ee.candidate,ee.kept)==(n,len(dev),len(names),len(kept))
 counts['eligibility']+=1
 X=np.nan_to_num((xx[kept].to_numpy()-means)/scales);V=np.nan_to_num((vv[kept].to_numpy()-means)/scales);nameidx={v:i for i,v in enumerate(kept)};pdim=len(kept);assert pdim==fit.n_features
 pred=sub(D,t,h,f,r).sort_values('origin_et_month');assert list(pred.origin_et_month)==list(dev.origin_et_month)
 if r=='intercept':
  check('intercept',fit.intercept,y.mean());check('intercept_prediction',pred.prediction_pp,np.full(len(dev),y.mean()));counts['intercept']+=1
 elif '_ridge' in r:
  lam={'01':.1,'10':10.,'100':100.}[tag[5:]];mu=y.mean();yc=y-mu
  w=X.T@np.linalg.solve(X@X.T+n*lam*np.eye(n),yc) if pdim>n else np.linalg.solve(X.T@X+n*lam*np.eye(pdim),X.T@yc)
  co=sub(CO,t,h,f,r).sort_values('feature');assert list(co.feature)==kept;check('ridge_coefficients',co.weight,w);check('ridge_intercept',fit.intercept,mu)
  check('ridge_KKT',fit.normal_residual,np.max(np.abs(X.T@(X@w-yc)/n+lam*w)));check('ridge_prediction',pred.prediction_pp,mu+V@w);counts['ridge']+=1;counts['coefficients']+=len(co)
 else:
  mtry=math.isqrt(pdim)
  master=RNG(seed);forecasts=[];nodes=leaves=md=0
  for ti in range(32):
   key=(t,h,f,r,ti);draw=bg[key];ts=master.next();assert int(draw.tree_seed)==ts;rng=RNG(ts);ids=np.array([rng.index(n) for _ in range(n)] if kind=='rf' else list(range(n)));assert list(ids)==[int(v) for v in draw.train_row_indices.split(';')];counts['draws']+=1;counts['sample_indices']+=n
   nn=ng[key];assert [v.node for v in nn]==list(range(len(nn)));cc=cg.get(key,{});visited=[];used=set()
   def walk(i,ids,parent,lev):
    global near_ties
    node=nn[i];visited.append(i);assert node.depth==lev and node.n==len(ids) and (pd.isna(node.parent) if parent is None else node.parent==parent);yy=y[ids];mu=yy.mean();sse=np.sum((yy-mu)**2);check('node_mean',node.mean,mu);check('node_sse',node.sse,sse);counts['nodes']+=1
    best=-np.inf;best_j=None;best_thr=None;valid_candidates=[];js=[]
    if lev<3 and len(ids)>=24:
     pool=list(range(pdim))
     for a in range(mtry):
      b=a+rng.index(pdim-a);pool[a],pool[b]=pool[b],pool[a]
     js=sorted(pool[:mtry]);assert i in cc;used.add(i);assert [nameidx[c.feature] for c in cc[i]]==js
     for j,c in zip(js,cc[i]):
      order=np.lexsort((ids,X[ids,j]));xs=X[ids[order],j];ys=yy[order]-mu;ks=np.arange(12,len(ids)-11);ks=ks[xs[ks-1]<xs[ks]]
      if kind=='et' and len(ks):
       ks=np.array([ks[rng.index(len(ks))]]);assert c.random_threshold==xs[ks[0]-1],(key,i,j,c.random_threshold,xs[ks[0]-1])
      else:assert pd.isna(c.random_threshold)
      counts['candidates']+=1
      if len(ks):
       sums=np.cumsum(ys)[ks-1];total=ys.sum();gains=sums*sums/ks+(total-sums)**2/(len(ids)-ks);a=int(np.argmax(gains));v=float(gains[a]);thr=xs[ks[a]-1];valid_candidates.append((j,thr))
       if v>best:best,best_j,best_thr=v,j,thr
    else:assert i not in cc
    if pd.isna(node.feature):
     assert best<=1e-12*max(1,sse)+1e-12 and pd.isna(node.left) and pd.isna(node.right);return
    j=nameidx[node.feature];thr=node.threshold;assert lev<3 and np.any(X[ids,j]==thr) and j in js
    if kind=='et':assert (j,thr) in valid_candidates
    li=ids[X[ids,j]<=thr];ri=ids[X[ids,j]>thr];assert len(li)>=12 and len(ri)>=12
    gain=sse-np.sum((y[li]-y[li].mean())**2)-np.sum((y[ri]-y[ri].mean())**2);check('gain',node.gain,gain);check('optimality',gain,best);assert gain>1e-12*max(1,sse)
    if j!=best_j or thr!=best_thr:near_ties+=1
    assert int(node.left)==i+1;walk(int(node.left),li,i,lev+1);walk(int(node.right),ri,i,lev+1)
   walk(0,ids,None,0);assert visited==list(range(len(nn))) and used==set(cc);nodes+=len(nn);leaves+=sum(pd.isna(v.feature) for v in nn);md=max(md,max(v.depth for v in nn))
   def predict(v):
    i=0
    while not pd.isna(nn[i].feature):
     node=nn[i];i=int(node.left if v[nameidx[node.feature]]<=node.threshold else node.right)
    return nn[i].mean
   forecasts.append([predict(v) for v in V])

  check('forest_prediction',pred.prediction_pp,np.array(forecasts).mean(0));counts['forest']+=1
 counts['predictions']+=len(pred)
assert counts['predictions']==len(D) and counts['preprocessing']==len(P) and counts['support']==len(S) and counts['eligibility']==len(E) and counts['nodes']==len(N) and counts['draws']==len(B) and counts['candidates']==len(C) and counts['coefficients']==len(CO)
assert counts['ridge']+counts['forest']+counts['intercept']==78
print(dict(counts));print(dict(err));print('numerical near ties',near_ties);print('PASS')
