"""C045 historical exploratory scoring; no model fitting."""
import csv,sys,pathlib,hashlib,math,collections,json
import numpy as np,pandas as pd
from statistics import NormalDist
p=pathlib.Path(sys.argv[1]);targets=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cohort=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert sha(cohort)=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert sha(targets)=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
rd=lambda n:pd.read_csv(p/n,float_precision='round_trip')
def write(n,header,rows):
 pd.DataFrame(rows,columns=header).to_csv(out/n,index=False,float_format='%.17g')
keys=['target','horizon','origin_et_month'];gkeys=['target','horizon','family','recipe']
c=pd.read_csv(cohort);c=c[c.partition=='assessment'].copy();l=pd.read_csv(targets,float_precision='round_trip')
assert len(l)==674 and not l.duplicated(['target','reference_month']).any()
c=c.merge(l[['target','reference_month','status','conservative_available_et_date','index_derived_mom_pp']],on=['target','reference_month'],validate='many_to_one')
assert len(c)==598 and (c.status=='matched').all() and (c.conservative_available_et_date==c.target_available_et_date).all() and (c.conservative_available_et_date>c.origin_et_month+'-01').all()
actual=c[keys+['index_derived_mom_pp']].rename(columns={'index_derived_mom_pp':'actual_pp'})
assert np.isfinite(actual.actual_pp).all() and not actual.duplicated(keys).any()
assert set(map(tuple,actual[keys].to_numpy()))==set(map(tuple,rd('assessment-keys.csv')[keys].to_numpy()))
actual.to_csv(out/'actuals.csv',index=False,float_format='%.17g')
def join(df):
 assert 'actual_pp' not in df;res=df.merge(actual,on=keys,validate='many_to_one');assert len(df)==len(res);return res

E=pd.read_csv('results/C040/m01/ensemble-predictions.csv',float_precision='round_trip').rename(columns={'ensemble':'recipe'});E['family']='ensemble'
assert len(E)==3700 and not E.duplicated(gkeys+['origin_et_month']).any()
F=pd.read_csv('results/C041/m02/ensemble-predictions.csv',float_precision='round_trip').rename(columns={'ensemble':'recipe'});F['family']='diversity'
assert len(F)==3526 and not F.duplicated(gkeys+['origin_et_month']).any()
G=pd.read_csv('results/C042/m02/ensemble-predictions.csv',float_precision='round_trip').rename(columns={'ensemble':'recipe'});G['family']='stacking'
assert len(G)==7709 and not G.duplicated(gkeys+['origin_et_month']).any()
H=pd.read_csv('results/C043/m02/ensemble-predictions.csv',float_precision='round_trip').rename(columns={'ensemble':'recipe'});H['family']='regime'
assert len(H)==3102 and not H.duplicated(gkeys+['origin_et_month']).any()
W=pd.read_csv('results/C044/m01/predictions.csv',float_precision='round_trip');W=W[W.fold=='assessment'].copy();W['family']='wavelet'
assert len(W)==4914
duplicates=W[W.recipe.isin(['component_l1','component_l10'])]
W=W[~W.recipe.isin(['component_l1','component_l10'])]
assert len(W)==3822 and len(duplicates)==1092
J=pd.read_csv('results/C045/m02/ensemble-predictions.csv',float_precision='round_trip').rename(columns={'ensemble':'recipe'});J['family']='hybrid'
A=pd.read_csv('results/C045/m02/components.csv',float_precision='round_trip');A=A[A.family=='augmentation']
assert len(J)==3928 and len(A)==1092
D=join(pd.concat([rd('point-predictions.csv'),E,F,G,H,W,J,A],ignore_index=True));assert len(D)==39041
assert len(D[gkeys].drop_duplicates())==713
lock=pathlib.Path('results/C045/m03-lock')
support=pd.read_csv(lock/'support.csv')
assert D.groupby(gkeys).size().to_dict()==support.set_index(gkeys).n.to_dict()
dup=join(duplicates)
dm=[]
for g,v in dup.groupby(gkeys):
 e=v.prediction_pp-v.actual_pp
 dm.append([*g,len(e),np.mean(abs(e)),np.sqrt(np.mean(e*e)),e.mean()])
write('duplicate-metrics.csv',gkeys+['n','mae_pp','rmse_pp','bias_pp'],dm)
D['absolute_error']=abs(D.prediction_pp-D.actual_pp)
common=pd.read_csv(lock/'common-keys.csv');assert len(common)==436
metric=[];losses={}
for g,v in D.groupby(gkeys):
 t=g[:2];e=v.prediction_pp-v.actual_pp
 losses[(*t,'point','absolute_error',*g[2:])]=dict(zip(v.origin_et_month,v.absolute_error))
 assert len(losses[(*t,'point','absolute_error',*g[2:])])==len(v)
 vc=v.merge(common,on=keys,validate='one_to_one')
 full_n=len(actual[(actual.target==t[0])&(actual.horizon==t[1])])
 for scope,z in [('available',v),('common',vc),('original_common_available',v.merge(rd('common-keys.csv'),on=keys,validate='one_to_one'))]+([('complete',v)] if len(v)==full_n else []):
  e=z.prediction_pp-z.actual_pp;metric.append([*g,scope,len(z),np.mean(abs(e)),np.sqrt(np.mean(e*e)),e.mean()])
m=pd.DataFrame(metric,columns=gkeys+['scope','n','mae_pp','rmse_pp','bias_pp'])
eligible=m.scope.isin(['common','complete']) & (m.family!='augmentation')
m['rank']=m.loc[eligible].groupby(['target','horizon','scope']).mae_pp.rank(method='min')
m.to_csv(out/'point-metrics.csv',index=False,float_format='%.17g')
C=pd.read_csv(lock/'contrasts.csv');K=pd.read_csv(lock/'contrast-keys.csv');assert len(C)==5144 and len(K)==246416
assert not K.duplicated(['id','origin_et_month']).any();keysets={k:set(v.origin_et_month) for k,v in K.groupby('id')}
paired=[];critrows=[];diffrows=[]
for t,cs in C.groupby(['target','horizon'],sort=True):
 dates=pd.period_range(actual[(actual.target==t[0])&(actual.horizon==t[1])].origin_et_month.min(),actual[(actual.target==t[0])&(actual.horizon==t[1])].origin_et_month.max(),freq='M').astype(str).tolist()
 mat=np.full((len(dates),len(cs)),np.nan)
 for j,r in enumerate(cs.itertuples(index=False)):
  a=losses[(*t,r.track,r.loss,r.new_family,r.new_recipe)];b=losses[(*t,r.track,r.loss,r.control_family,r.control_recipe)]
  origins=set(a)&set(b);assert origins==keysets[r.id] and len(origins)==r.n
  for i,o in enumerate(dates):
   if o in origins:mat[i,j]=a[o]-b[o];diffrows.append([r.id,o,a[o],b[o],mat[i,j]])
 mask=np.isfinite(mat);n=mask.sum(0);delta=np.nanmean(mat,axis=0);constant=np.array([np.ptp(mat[mask[:,j],j])==0 for j in range(len(cs))])
 for block in (6,12,24):
  rng=np.random.default_rng(20261211);starts=rng.integers(0,len(dates),size=(10000,math.ceil(len(dates)/block)))
  ix=((starts[:,:,None]+np.arange(block))%len(dates)).reshape(10000,-1)[:,:len(dates)]
  counts=np.zeros((10000,len(dates)),dtype=np.int16)
  np.add.at(counts,(np.arange(10000)[:,None],ix),1)
  denom=counts@mask.astype(float);num=counts@np.nan_to_num(mat);draw=np.divide(num,denom,out=np.full_like(num,np.nan),where=denom>0)
  valid=np.isfinite(draw).sum(0);sd=np.nanstd(draw,axis=0,ddof=1);lo,hi=np.nanpercentile(draw,[2.5,97.5],axis=0)
  eligible=(n>=24)&(valid>=9500);nondeg=eligible&~constant&(sd>0)&np.isfinite(sd)&(np.nanmax(draw,axis=0)>np.nanmin(draw,axis=0))
  joint=np.isfinite(draw[:,nondeg]).all(1);nj=int(sum(joint));crit=np.nan
  if nondeg.any() and nj>=9500:crit=np.quantile(np.max(abs((draw[joint][:,nondeg]-delta[nondeg])/sd[nondeg]),axis=1),.995,method='higher')
  critrows.append([*t,block,block==max(6,t[1]),len(cs),int(sum(nondeg)),int(sum(eligible&constant)),nj,crit])
  for j,r in enumerate(cs.itertuples(index=False)):
   v=mat[mask[:,j],j];status='resolved';a=b=np.nan
   if not eligible[j]:status='insufficient_support'
   elif constant[j]:status='constant';a=b=delta[j]
   elif not nondeg[j] or not np.isfinite(crit):status='unresolved'
   else:a=delta[j]-crit*sd[j];b=delta[j]+crit*sd[j]
   paired.append([r.id,*t,r.track,r.loss,r.contrast,r.new_family,r.new_recipe,r.control_family,r.control_recipe,block,block==max(6,t[1]),n[j],valid[j],delta[j],sd[j],lo[j] if eligible[j] else np.nan,hi[j] if eligible[j] else np.nan,a,b,status,int(sum(v<0)),int(sum(v==0)),int(sum(v>0))])

assert len(paired)==15432 and len(diffrows)==246416 and len(critrows)==30
write('paired-losses.csv',['id','origin_et_month','new_loss','control_loss','delta'],diffrows)
write('paired-intervals.csv',['id','target','horizon','track','loss','contrast','new_family','new_recipe','control_family','control_recipe','block_months','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','simultaneous_lo','simultaneous_hi','status','wins','ties','losses'],paired)
write('critical-values.csv',['target','horizon','block_months','primary','contrasts','nondegenerate','constant','joint_valid_draws','critical_value'],critrows)

print('PASS',len(actual),len(J),len(m),len(paired),len(diffrows))
