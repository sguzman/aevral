import pathlib,sys,hashlib,zipfile,io
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='3074d74980dbdb55bf6c9a965ae2de910bbc365b06b01416835b15e9b3d945ec'
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for l in z.read('EVIDENCE.sha256').decode().splitlines():
  h,n=l.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
 D=pd.read_csv(z.open('matched-development.csv'),float_precision='round_trip')
 C=pd.read_csv(z.open('fit-measurements.csv'),keep_default_na=False)
assert len(D)==171360 and len(C)==19980
key=['target','horizon','family','recipe'];assert not D.duplicated(key+['fold','origin']).any()
mem=pd.read_csv('results/C037/m00/slice-membership.csv')
assert len(mem)==840 and not mem.duplicated(['target','horizon','fold','origin']).any()
D=D.merge(mem[['target','horizon','fold','origin','regime']],on=['target','horizon','fold','origin'],validate='many_to_one')
D['err']=D.prediction_pp-D.actual_pp;D['ae']=D.err.abs();D['sq']=D.err**2
def metrics(d,k):return d.groupby(k).agg(n=('ae','size'),mae_pp=('ae','mean'),rmse_pp=('sq',lambda x:np.sqrt(x.mean())),bias_pp=('err','mean')).reset_index()
A=metrics(D,key);F=metrics(D,key+['fold']);assert len(A)==2040 and len(F)==6120 and (A.n==84).all()
A['rank']=A.groupby(['target','horizon']).mae_pp.rank(method='min').astype(int)
F['rank']=F.groupby(['target','horizon','fold']).mae_pp.rank(method='min').astype(int)
g=F.groupby(key).agg(worst_fold_mae_pp=('mae_pp','max'),mean_fold_rank=('rank','mean'),sd_fold_rank=('rank',lambda x:x.std(ddof=0))).reset_index()
A=A.merge(g,on=key,validate='one_to_one')
G=metrics(D,key+['regime']);G=G[G.n>=12];w=G.groupby(key).mae_pp.max().rename('worst_supported_regime_mae_pp').reset_index();A=A.merge(w,on=key,validate='one_to_one')
for recipe in ['latest','mean12']:
 b=A[(A.family=='b01')&(A.recipe==recipe)][['target','horizon','mae_pp']].rename(columns={'mae_pp':recipe+'_mae'})
 assert len(b)==10;A=A.merge(b,on=['target','horizon'],validate='many_to_one');A['ratio_vs_'+recipe]=A.mae_pp/A[recipe+'_mae']
leaders=A.sort_values(['target','horizon','family','mae_pp','recipe']).groupby(['target','horizon','family']).head(1)
assert len(leaders)==230
contrasts=pd.read_csv('campaigns/038-inflation-tournament/M01-contrasts.csv');assert len(contrasts)==93
rows=[]
for (t,h),d in D.groupby(['target','horizon']):
 x=d.pivot(index=['fold','origin'],columns=['family','recipe'],values='ae').sort_index();assert x.shape==(84,204)
 for r in contrasts.itertuples(index=False):
  a=x[r.new_family,r.new_recipe];b=x[r.control_family,r.control_recipe];delta=a-b
  rows.append([t,h,*r,a.mean(),b.mean(),delta.mean(),int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())])
ab=pd.DataFrame(rows,columns=['target','horizon',*contrasts.columns,'new_mae','control_mae','delta_mae_pp','wins','ties','losses']);assert len(ab)==930
axes=[]
for r in A.itertuples(index=False):
 axis=None
 if r.family in ['n01','n02','n03','n04']:axis='parameters'
 elif r.family in ['t01','t02','t03','p01','q01','r01'] and ('_ridge' not in r.recipe):axis='n_nodes'
 elif r.family in ['m01','p01','q01','r01'] and '_ridge' in r.recipe:axis='n_features'
 if axis is None:continue
 c=C[(C.target==r.target)&(C.horizon.astype(str)==str(r.horizon))&(C.family==r.family)&(C.recipe==r.recipe)&(C.field==axis)&(C.status=='passed')]
 assert not c.fold.duplicated().any()
 v=pd.to_numeric(c.value);complete=len(v)==3 and set(c.fold)=={'D1','D2','D3'}
 axes.append([r.target,r.horizon,r.family,r.recipe,axis,len(v),complete,v.mean() if complete else np.nan,v.min() if complete else np.nan,v.max() if complete else np.nan,r.mae_pp])
P=pd.DataFrame(axes,columns=key+['axis','folds_measured','complete','mean_complexity','min_complexity','max_complexity','mae_pp']);P['pareto']=False
for _,g in P[P.complete].groupby(['target','horizon','axis']):
 for i,r in g.iterrows():
  dominated=((g.mean_complexity<=r.mean_complexity)&(g.mae_pp<=r.mae_pp)&((g.mean_complexity<r.mean_complexity)|(g.mae_pp<r.mae_pp))).any();P.loc[i,'pareto']=not dominated
for name,df in [('rankings',A.sort_values(['target','horizon','rank','family','recipe'])),('fold-rankings',F),('family-leaders',leaders),('matched-ablations',ab),('complexity-pareto',P)]:
 df.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
print('PASS',len(D),len(A),len(F),len(leaders),len(ab),len(P),int(P.complete.sum()),int(P.pareto.sum()),'zero new fits')
