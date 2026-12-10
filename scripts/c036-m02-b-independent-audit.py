import numpy as np,pandas as pd,zipfile,hashlib,pathlib,io,collections,sys,math
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
import csv
root=pathlib.Path('results/C036/m01')
for line in (root/'EVIDENCE.sha256').read_text().splitlines():
 h,n=line.split();assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
with open('results/C036/m02-b/artifact.csv',newline='') as f: registry=list(csv.DictReader(f))
assert len(registry)==1
digest=registry[0]['sha256'];assert len(digest)==64
assert (p/'c036-m02-b.zip').stat().st_size==int(registry[0]['zip_bytes'])
files={'panel':('c035-panel.zip','547c2d60d521fffe0b284d9d070c178a5e5ccf0afb4640efc054615f5acb444a'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'forest':('c036-m02-b.zip',digest)}
z={}
for k,(name,sha) in files.items():
 b=(p/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha;z[k]=zipfile.ZipFile(io.BytesIO(b))
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split();assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month');lab=rd('labels','b00/preassessment.csv');assert len(lab)==2428 and lab.partition.isin(['train','development','gap']).all() and (lab.target_available_et_date<='2021-01-01').all()
# Independently derive each feature from the actual issue date and source forecast key.
rates=pd.read_csv(root/'aligned-survey-forecasts.csv',float_precision='round_trip')
assert len(rates)==840 and rates.forecast_annualized_pp.notna().sum()==700
assert not rates.duplicated(['series','survey_quarter','quarter_horizon']).any()
dates=rates[['survey_quarter','release_date']].drop_duplicates().sort_values('release_date')
assert len(dates)==84 and dates.survey_quarter.is_unique and dates.release_date.is_unique
names=[f'{tag}_q{h}' for tag in ['CPI','CORECPI'] for h in range(5)]
spf_names=['SPF__'+v for v in names]
def monthnum(v):return int(v[:4])*12+int(v[5:7])-1
lookup=rates.set_index(['survey_quarter','series','quarter_horizon']).forecast_annualized_pp
new=[]
for o in panel.index:
 q=dates[dates.release_date<o+'-01']
 values=[np.nan]*10
 if len(q):
  last=q.iloc[-1]
  if monthnum(o)-monthnum(last.release_date)<=4:
   values=[lookup.loc[last.survey_quarter,tag,h] for tag in ['CPI','CORECPI'] for h in range(5)]
 new.append(values)
spf=pd.DataFrame(new,index=panel.index,columns=spf_names)
assert len(spf)==322 and spf.notna().sum().sum()==2110
record=pd.read_csv(root/'monthly-professional-features.csv',float_precision='round_trip').set_index('origin_et_month')
assert record.index.is_unique and set(record.index)==set(panel.index)
assert np.array_equal(spf.to_numpy(),record.loc[panel.index,names].to_numpy(),equal_nan=True)
panel=pd.concat([panel,spf],axis=1)
F,N,P,E,D,M,B,C=[rd('forest',n+'.csv') for n in ['fits','nodes','preprocessing','eligibility','development-predictions','development-metrics','draws','candidates']];assert len(F)==120 and (F.status=='passed').all() and len(D)==10080 and len(M)==480 and len(E)==270 and len(B)==3840
RF=rd('forest','ridge-fits.csv');CO=rd('forest','coefficients.csv');assert len(RF)==240 and (RF.status=='passed').all()
dictionary=rd('panel','feature-dictionary.csv')
base_names=list(dictionary[~dictionary.series.isin(['PCPI','PCPIX','PPPI','PPPIX'])].feature)
ppi_names=list(dictionary[dictionary.series.isin(['PPPI','PPPIX'])].feature)
assert len(base_names)==850 and len(ppi_names)==10
monthly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='M')].feature)
quarterly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='Q')].feature)
cpi=['lag'+str(i) for i in range(2,14)]
blocks={'cpi':cpi,'monthly':monthly,'quarterly':quarterly,'macro':base_names,'combined':cpi+base_names,'cpi_ppi':cpi+ppi_names,'expanded':cpi+base_names+ppi_names,'cpi_spf':cpi+spf_names,'expanded_spf':cpi+base_names+ppi_names+spf_names}
assert len(P)==131160
mask64=(1<<64)-1
class RNG:
 def __init__(self,seed):self.s=int(seed)
 def next(self):
  self.s=(self.s+0x9e3779b97f4a7c15)&mask64;z=self.s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask64;z=((z^(z>>27))*0x94d049bb133111eb)&mask64;return z^(z>>31)
 def index(self,n):return self.next()%n
keys=['target','horizon','fold','recipe','tree'];ng={k:list(v.sort_values('node').itertuples(index=False)) for k,v in N.groupby(keys,sort=False)};cg={}
for k,v in C.groupby(keys,sort=False):
 cc=collections.defaultdict(list)
 for c in v.itertuples(index=False):cc[c.node].append(c)
 cg[k]=cc
bg={tuple(getattr(v,k) for k in keys):v for v in B.itertuples(index=False)};counts=collections.Counter();err=collections.defaultdict(float);near_ties=0
from functools import reduce
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month');xx=pd.concat([g[['lag'+str(i) for i in range(2,14)]],panel.loc[g.origin_et_month].set_axis(g.index)],axis=1)
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)&(g.partition!='gap');dev=(g.partition=='development')&(g.development_fold==f);n=sum(tr);assert n==nb-h and sum(dev)==nd
  y=g.loc[tr,'actual_pp'].to_numpy();yd=g.loc[dev,'actual_pp'].to_numpy()
  def sub(df):return df[(df.target==t)&(df.horizon==h)&(df.fold==f)]
  for block,names in blocks.items():
   pp=sub(P);pp=pp[pp.block==block].sort_values('feature');assert list(pp.feature)==sorted(names)
   seen=set();status=[]
   for row in pp.itertuples(index=False):
    a=xx.loc[tr,row.feature].to_numpy();v=a[np.isfinite(a)];k=len(v);assert k==row.finite
    if k<24 or 4*k<n:decision='coverage'
    else:
     m=seq(v)/k;sd=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n)
     if sd<=1e-12:decision='constant'
     else:
      key=tuple(None if np.isnan(q) else float(q) for q in a)
      decision='duplicate' if key in seen else 'kept';seen.add(key)
    assert row.status==decision,(t,h,f,block,row.feature,row.status,decision)
    status.append(decision);counts['preprocessing']+=1
    if decision=='kept':check('mean',row.mean,m);check('scale',row.scale,sd)
   ee=sub(E);ee=ee[ee.block==block].iloc[0];assert (ee.n_train,ee.n_dev,ee.candidate,ee.kept,ee.coverage_dropped,ee.constant_dropped,ee.duplicate_dropped)==(n,nd,len(names),status.count('kept'),status.count('coverage'),status.count('constant'),status.count('duplicate'))
   counts['eligibility']+=1
   if block not in ['cpi','cpi_spf','expanded','expanded_spf']:continue
   pp=sub(P);pp=pp[(pp.block==block)&(pp.status=='kept')].sort_values('feature');kept=list(pp.feature);means=[];scales=[]
   for name in kept:
    v=xx.loc[tr,name].dropna().to_numpy();m=seq(v)/len(v);s=math.sqrt(seq([(float(q)-m)*(float(q)-m) for q in v])/n);means.append(m);scales.append(s)
   check('mean',pp['mean'],means);check('scale',pp.scale,scales)
   X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-means)/scales);V=(xx.loc[dev,kept].to_numpy()-means)/scales;missing=np.isnan(V).sum(1);V=np.nan_to_num(V);nameidx={v:i for i,v in enumerate(kept)};pdim=len(kept);mtry=math.isqrt(pdim)
   for lam,tag in [(.1,'01'),(10.,'10')]:
    r=f'{block}_ridge{tag}';fit=sub(RF);fit=fit[fit.recipe==r].iloc[0]
    assert (fit.n_train,fit.n_features,fit.cutoff,fit.solver)==(n,pdim,cut,'dual' if pdim>n else 'primal')
    mu=y.mean();yc=y-mu
    w=X.T@np.linalg.solve(X@X.T+n*lam*np.eye(n),yc) if pdim>n else np.linalg.solve(X.T@X+n*lam*np.eye(pdim),X.T@yc)
    co=sub(CO);co=co[co.recipe==r].sort_values('feature');assert list(co.feature)==kept
    check('ridge_coefficients',co.weight,w);check('ridge_intercept',fit.intercept,mu)
    residual=np.max(np.abs(X.T@(X@w-yc)/n+lam*w));check('ridge_KKT',fit.normal_residual,residual)
    pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing)
    check('actual',pred.actual_pp,yd);check('ridge_prediction',pred.prediction_pp,mu+V@w)
    counts['ridge_fits']+=1;counts['coefficients']+=len(co);counts['predictions']+=len(pred)
   for kind in ['et']:
    for seed in [42]:
     r=f'{block}_{kind}_s{seed}';fit=sub(F);fit=fit[fit.recipe==r].iloc[0];assert fit.n_train==n and fit.n_features==pdim and fit.cutoff==cut and fit.seed==seed and fit.trees==32 and fit.mtry==mtry and fit.depth_limit==3 and fit.leaf_min==12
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
     assert (fit.n_nodes,fit.n_leaves,fit.max_depth)==(nodes,leaves,md);counts['fits']+=1
     pred=sub(D);pred=pred[pred.recipe==r].sort_values('origin');assert list(pred.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(pred.missing_features,missing);check('actual',pred.actual_pp,yd);check('prediction',pred.prediction_pp,np.array(forecasts).mean(0));counts['predictions']+=len(pred)
 print(t,h,dict(counts),flush=True)
for m in M.itertuples(index=False):
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'nodes':len(N),'draws':len(B),'sample_indices':sum(len(v.split(';')) for v in B.train_row_indices),'candidates':len(C),'fits':len(F),'ridge_fits':len(RF),'coefficients':len(CO),'preprocessing':len(P),'eligibility':len(E),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('near_ties',near_ties);print('PASS')
