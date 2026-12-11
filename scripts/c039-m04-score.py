"""C039 score only frozen, independently verified historical assessment forecasts."""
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
D=join(rd('point-predictions.csv'));assert len(D)==12162
D['error_pp']=D.prediction_pp-D.actual_pp;D['absolute_error']=abs(D.error_pp);D.to_csv(out/'joined-point.csv',index=False,float_format='%.17g')
common=rd('common-keys.csv');full=rd('support.csv').set_index(gkeys)
metric=[];losses={}
def put(t,track,loss,f,r,origins,values):
 k=(*t,track,loss,f,r);v=dict(zip(origins,values));assert len(v)==len(origins) and k not in losses and np.isfinite(values).all();losses[k]=v
for g,v in D.groupby(gkeys):
 t=g[:2];n=len(v);s=full.loc[g];assert n==s.n
 put(t,'point','absolute_error',*g[2:],v.origin_et_month,v.absolute_error)
 vc=v.merge(common,on=keys,validate='one_to_one');assert len(vc)==s.common_n
 for scope,z in [('available',v),('common',vc)]+([('complete',v)] if n==s.full_n else []):
  e=z.error_pp.to_numpy();metric.append([*g,scope,len(z),np.mean(abs(e)),np.sqrt(np.mean(e*e)),e.mean()])
m=pd.DataFrame(metric,columns=gkeys+['scope','n','mae_pp','rmse_pp','bias_pp'])
m['rank']=m.groupby(['target','horizon','scope']).mae_pp.rank(method='min').where(m.scope!='available')
m.to_csv(out/'point-metrics.csv',index=False,float_format='%.17g')
P=join(rd('probabilistic-predictions.csv'));assert len(P)==2392
R=rd('residuals.csv');T=rd('distribution-parameters.csv').set_index(['target','horizon','recipe'])
pg=['target','horizon','recipe','distribution'];pm=[];bins=[];probrows=[]
N=NormalDist()
for g,v in P.groupby(pg):
 t=g[:2];recipe,dist=g[2:];v=v.copy();par=T.loc[(*t,recipe)]
 res=R[(R.target==t[0])&(R.horizon==t[1])&(R.recipe==recipe)].sort_values('index').residual.to_numpy()
 y=v.actual_pp.to_numpy();point=v.point_pp.to_numpy();assert len(res)==par.n_calibration
 if dist=='empirical':crps=np.abs(point[:,None]+res-y[:,None]).mean(1)-par.empirical_pair_half
 else:
  assert dist=='gaussian';sd=par.residual_sd;z=(y-point-par.residual_mean)/sd
  cdf=np.array([N.cdf(x) for x in z]);pdf=np.exp(-z*z/2)/math.sqrt(2*math.pi);crps=sd*(z*(2*cdf-1)+2*pdf-1/math.sqrt(math.pi))
 assert np.min(crps)>=-1e-12
 b0=(v.p_positive.to_numpy()-(y>0))**2;b2=(v.p_ge_point2.to_numpy()-(y>=.2))**2
 for loss,a in [('crps',crps),('brier_positive',b0),('brier_ge_point2',b2)]:put(t,'probability',loss,recipe,dist,v.origin_et_month,a)
 v['crps']=crps;v['brier_positive']=b0;v['brier_ge_point2']=b2;probrows.append(v)
 row=[*g,len(v),crps.mean(),b0.mean(),b2.mean(),np.mean((v.p_positive>=.5)==(y>0)),np.mean((v.p_ge_point2>=.5)==(y>=.2))]
 for level in (50,80,95):
  lo=v['lo'+str(level)];hi=v['hi'+str(level)];row.extend([np.mean((lo<=y)&(y<=hi)),np.mean(hi-lo)])
 pm.append(row)
 for event,pp,yy in [('positive',v.p_positive,y>0),('ge_point2',v.p_ge_point2,y>=.2)]:
  ids=np.minimum(4,np.floor(pp*5).astype(int))
  for b in range(5):
   mask=ids==b;num=int(sum(mask));bins.append([*g,event,b,num,pp[mask].mean() if num else np.nan,yy[mask].mean() if num else np.nan])
write('probability-metrics.csv',pg+['n','crps','brier_positive','brier_ge_point2','accuracy_positive','accuracy_ge_point2']+[f'{x}{l}' for l in (50,80,95) for x in ('coverage','width')],pm)
write('calibration-bins.csv',pg+['event','bin','n','mean_probability','observed_frequency'],bins)
pd.concat(probrows).to_csv(out/'joined-probability.csv',index=False,float_format='%.17g')
Q=join(rd('quantile-predictions.csv').rename(columns={'origin':'origin_et_month'}));assert len(Q)==1196
qm=[];qrows=[];taus=np.array([.1,.5,.9])
for g,v in Q.groupby(gkeys):
 t=g[:2];y=v.actual_pp.to_numpy()
 for mode in ('conditional','unconditional'):
  q=v[[('unconditional_' if mode=='unconditional' else '')+x for x in ['q10','q50','q90']]].to_numpy()
  e=y[:,None]-q;pin=np.maximum(taus*e,(taus-1)*e);cross=(np.diff(q,axis=1)<0).any(1);assert not cross.any()
  put(t,'quantile','mean_pinball',g[3],mode,v.origin_et_month,pin.mean(1))
  qm.append([*g,mode,len(v),*pin.mean(0),np.mean((q[:,0]<=y)&(y<=q[:,2])),np.mean(q[:,2]-q[:,0]),*(y[:,None]<=q).mean(0),int(sum(cross))])
  x=v[keys+['family','recipe','actual_pp']].copy();x['mode']=mode
  for i,name in enumerate(['q10','q50','q90']):x[name]=q[:,i];x['pinball'+name[1:]]=pin[:,i]
  qrows.append(x)
write('quantile-metrics.csv',gkeys+['mode','n','pinball10','pinball50','pinball90','coverage80','width80','calibration10','calibration50','calibration90','crossings'],qm)
pd.concat(qrows).to_csv(out/'joined-quantile.csv',index=False,float_format='%.17g')
C=rd('contrasts.csv');K=rd('contrast-keys.csv');assert len(C)==555 and len(K)==32341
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
assert len(paired)==1665 and len(diffrows)==32341 and len(critrows)==30
write('paired-losses.csv',['id','origin_et_month','new_loss','control_loss','delta'],diffrows)
write('paired-intervals.csv',['id','target','horizon','track','loss','contrast','new_family','new_recipe','control_family','control_recipe','block_months','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','simultaneous_lo','simultaneous_hi','status','wins','ties','losses'],paired)
write('critical-values.csv',['target','horizon','block_months','primary','contrasts','nondegenerate','constant','joint_valid_draws','critical_value'],critrows)
assert len(pm)==40 and len(bins)==400 and len(qm)==40
print('PASS',len(actual),len(D),len(m),len(P),len(pm),len(Q),len(qm),len(paired),len(diffrows),'no new fits')
