"""Independent C039 outcome join, loss and direct-index bootstrap replay."""
import csv,math,sys,pathlib,hashlib,collections,statistics
import numpy as np
from statistics import NormalDist
p,t,s=map(pathlib.Path,sys.argv[1:4])
def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def key(r):return r['target'],int(r['horizon']),r['origin_et_month']
def group(r):return r['target'],int(r['horizon']),r['family'],r['recipe']
def index(rows,fn):
 d={fn(r):r for r in rows};assert len(d)==len(rows);return d
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cohort=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert sha(cohort)=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert sha(t)=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
labels=index(read(t),lambda r:(r['target'],r['reference_month']));assert len(labels)==674
actual={}
for r in read(cohort):
 if r['partition']!='assessment':continue
 l=labels[r['target'],r['reference_month']]
 assert l['status']=='matched' and l['conservative_available_et_date']==r['target_available_et_date'] and l['conservative_available_et_date']>r['origin_et_month']+'-01'
 assert key(r) not in actual;actual[key(r)]=float(l['index_derived_mom_pp'])
assert len(actual)==598
assert actual=={key(r):float(r['actual_pp']) for r in read(s/'actuals.csv')}
assert set(actual)=={key(r) for r in read(p/'assessment-keys.csv')}
err=collections.defaultdict(float);count=collections.Counter()
def ck(name,a,b,tol=1e-10):
 a=float(a) if a!='' else math.nan;b=float(b) if b!='' else math.nan
 if math.isnan(a) or math.isnan(b):assert math.isnan(a) and math.isnan(b),(name,a,b);return
 e=abs(a-b);assert e<=tol,(name,a,b,e);err[name]=max(err[name],e)
def fields(name,row,vals):
 for k,v in vals.items():ck(name+'_'+k,row[k],v)
mean=statistics.fmean
loss=collections.defaultdict(dict);point=collections.defaultdict(dict)
jp=index(read(s/'joined-point.csv'),lambda r:(group(r),r['origin_et_month']))
for r in read(p/'point-predictions.csv'):
 g=group(r);o=r['origin_et_month'];y=actual[key(r)];pred=float(r['prediction_pp']);e=pred-y
 z=jp[g,o];assert z['source']==r['source'];fields('point_join',z,{'actual_pp':y,'prediction_pp':pred,'error_pp':e,'absolute_error':abs(e)})
 point[g][o]=e;loss[(*g[:2],'point','absolute_error',*g[2:])][o]=float(z['absolute_error']);count['point']+=1
assert count['point']==len(jp)==12162
cm=collections.defaultdict(set);fm=collections.defaultdict(set)
for r in read(p/'common-keys.csv'):cm[key(r)[:2]].add(key(r)[2])
for k in actual:fm[k[:2]].add(k[2])
metrics=index(read(s/'point-metrics.csv'),lambda r:(group(r),r['scope']));rankgroups=collections.defaultdict(list)
for g,v in point.items():
 scopes={'available':set(v),'common':cm[g[:2]]}
 if set(v)==fm[g[:2]]:scopes['complete']=set(v)
 for scope,keys in scopes.items():
  es=[v[o] for o in sorted(keys)];r=metrics[g,scope];fields('point_metric',r,{'n':len(es),'mae_pp':mean(map(abs,es)),'rmse_pp':math.sqrt(mean(e*e for e in es)),'bias_pp':mean(es)})
  if scope=='available':assert r['rank']==''
  else:rankgroups[g[:2],scope].append(r)
  count['point_metrics']+=1
assert count['point_metrics']==len(metrics)
for rows in rankgroups.values():
 for r in rows:assert int(float(r['rank']))==1+sum(float(q['mae_pp'])<float(r['mae_pp']) for q in rows)
res=collections.defaultdict(list)
for r in read(p/'residuals.csv'):res[r['target'],int(r['horizon']),r['recipe']].append(float(r['residual']))
params=index(read(p/'distribution-parameters.csv'),lambda r:(r['target'],int(r['horizon']),r['recipe']))
def pg(r):return r['target'],int(r['horizon']),r['recipe'],r['distribution']
jprob=index(read(s/'joined-probability.csv'),lambda r:(pg(r),r['origin_et_month']));probs=collections.defaultdict(list)
N=NormalDist()
for r in read(p/'probabilistic-predictions.csv'):
 g=pg(r);o=r['origin_et_month'];y=actual[key(r)];pred=float(r['point_pp']);rr=res[g[:3]];par=params[g[:3]]
 if g[3]=='empirical':
  # Independent pairwise CRPS identity (all pairs, rather than sorted weights).
  crps=mean(abs(pred+v-y) for v in rr)-mean(abs(x-z) for x in rr for z in rr)/2
 else:
  sd=float(par['residual_sd']);z=(y-pred-float(par['residual_mean']))/sd
  crps=sd*(z*math.erf(z/math.sqrt(2))+math.sqrt(2/math.pi)*math.exp(-z*z/2)-1/math.sqrt(math.pi))
 p0=float(r['p_positive']);p2=float(r['p_ge_point2']);a0=y>0;a2=y>=.2
 b0=(p0-a0)**2;b2=(p2-a2)**2
 j=jprob[g,o];fields('prob_join',j,{'actual_pp':y,'crps':crps,'brier_positive':b0,'brier_ge_point2':b2})
 row={'crps':crps,'brier_positive':b0,'brier_ge_point2':b2,'accuracy_positive':(p0>=.5)==a0,'accuracy_ge_point2':(p2>=.5)==a2}
 for level in (50,80,95):
  lo=float(r['lo'+str(level)]);hi=float(r['hi'+str(level)])
  row['coverage'+str(level)]=lo<=y<=hi;row['width'+str(level)]=hi-lo
 probs[g].append((row,p0,p2,a0,a2))
 for k in ['crps','brier_positive','brier_ge_point2']:loss[(*g[:2],'probability',k,*g[2:])][o]=float(j[k])
 count['probability']+=1
assert count['probability']==len(jprob)==2392
pm=index(read(s/'probability-metrics.csv'),pg)
bins=index(read(s/'calibration-bins.csv'),lambda r:(pg(r),r['event'],int(r['bin'])))
for g,v in probs.items():
 fields('prob_metric',pm[g],{'n':len(v),**{k:mean(x[0][k] for x in v) for k in v[0][0]}});count['prob_metrics']+=1
 for event,pi,ai in [('positive',1,3),('ge_point2',2,4)]:
  for b in range(5):
   z=[x for x in v if min(4,int(x[pi]*5))==b];r=bins[g,event,b]
   fields('calibration_bin',r,{'n':len(z),'mean_probability':mean(x[pi] for x in z) if z else math.nan,'observed_frequency':mean(x[ai] for x in z) if z else math.nan});count['bins']+=1
assert count['prob_metrics']==len(pm)==40 and count['bins']==len(bins)==400
jq=index(read(s/'joined-quantile.csv'),lambda r:(group(r),r['mode'],r['origin_et_month']));quant=collections.defaultdict(list)
for r in read(p/'quantile-predictions.csv'):
 g=group(r);o=r['origin'];y=actual[(*g[:2],o)]
 for mode in ['conditional','unconditional']:
  prefix='unconditional_' if mode=='unconditional' else '';qs=[float(r[prefix+'q'+str(k)]) for k in (10,50,90)]
  pin=[(y-q)*tau if y>=q else (q-y)*(1-tau) for q,tau in zip(qs,(.1,.5,.9))]
  j=jq[g,mode,o];fields('quantile_join',j,{'actual_pp':y,**{'q'+str(k):v for k,v in zip((10,50,90),qs)},**{'pinball'+str(k):v for k,v in zip((10,50,90),pin)}})
  row={**{'pinball'+str(k):v for k,v in zip((10,50,90),pin)},'coverage80':qs[0]<=y<=qs[2],'width80':qs[2]-qs[0],**{'calibration'+str(k):y<=v for k,v in zip((10,50,90),qs)},'crossings':not qs[0]<=qs[1]<=qs[2]}
  quant[g,mode].append(row);loss[(*g[:2],'quantile','mean_pinball',g[3],mode)][o]=mean(float(j['pinball'+str(k)]) for k in (10,50,90));count['quantile']+=1
assert count['quantile']==len(jq)==2392
qm=index(read(s/'quantile-metrics.csv'),lambda r:(group(r),r['mode']))
for g,v in quant.items():
 fields('quantile_metric',qm[g],{'n':len(v),**{k:sum(x[k] for x in v) if k=='crossings' else mean(x[k] for x in v) for k in v[0]}});count['quantile_metrics']+=1
assert count['quantile_metrics']==len(qm)==40
C=read(p/'contrasts.csv');K=collections.defaultdict(set)
for r in read(p/'contrast-keys.csv'):K[r['id']].add(r['origin_et_month'])
PL=index(read(s/'paired-losses.csv'),lambda r:(r['id'],r['origin_et_month']));I=index(read(s/'paired-intervals.csv'),lambda r:(r['id'],int(r['block_months'])))
crit=index(read(s/'critical-values.csv'),lambda r:(r['target'],int(r['horizon']),int(r['block_months'])))
bytask=collections.defaultdict(list)
for r in C:bytask[r['target'],int(r['horizon'])].append(r)
def mi(o):return int(o[:4])*12+int(o[5:])-1
def date(m):return f'{m//12:04d}-{m%12+1:02d}'
for t,rows in sorted(bytask.items()):
 dates=[date(m) for m in range(mi(min(fm[t])),mi(max(fm[t]))+1)];ncal=len(dates)
 ds=[]
 for r in rows:
  prefix=(*t,r['track'],r['loss']);a=loss[(*prefix,r['new_family'],r['new_recipe'])];b=loss[(*prefix,r['control_family'],r['control_recipe'])]
  assert set(a)&set(b)==K[r['id']] and len(K[r['id']])==int(r['n'])
  d=np.full(ncal,np.nan)
  for i,o in enumerate(dates):
   if o not in K[r['id']]:continue
   z=PL[r['id'],o];fields('paired_loss',z,{'new_loss':a[o],'control_loss':b[o],'delta':a[o]-b[o]})
   # Exact stored loss differences have been numerically verified; preserve zero ties.
   d[i]=float(z['delta']);count['paired_keys']+=1
  ds.append(d)
 mat=np.array(ds).T;mask=np.isfinite(mat);n=mask.sum(0);delta=np.array([mean(d[np.isfinite(d)]) for d in ds]);constant=np.array([np.ptp(d[np.isfinite(d)])==0 for d in ds])
 for block in (6,12,24):
  rng=np.random.default_rng(20261211);starts=rng.integers(0,ncal,size=(10000,math.ceil(ncal/block)))
  ix=np.column_stack([(starts[:,j//block]+j%block)%ncal for j in range(ncal)])
  # Direct indexed means, not count-weighted matrix multiplication.
  draw=np.column_stack([np.nanmean(d[ix],axis=1) for d in ds])
  valid=np.isfinite(draw).sum(0);sd=np.nanstd(draw,axis=0,ddof=1);lo,hi=np.nanpercentile(draw,[2.5,97.5],axis=0)
  elig=(n>=24)&(valid>=9500);nondeg=elig&~constant&(sd>0)&np.isfinite(sd)&(np.nanmax(draw,axis=0)>np.nanmin(draw,axis=0))
  joint=np.isfinite(draw[:,nondeg]).all(1);nj=int(joint.sum());cv=math.nan
  if nondeg.any() and nj>=9500:
   maxima=np.sort(np.max(abs((draw[joint][:,nondeg]-delta[nondeg])/sd[nondeg]),axis=1));cv=maxima[math.ceil(.995*(len(maxima)-1))]
  z=crit[(*t,block)];fields('critical',z,{'contrasts':len(rows),'nondegenerate':int(nondeg.sum()),'constant':int((elig&constant).sum()),'joint_valid_draws':nj,'critical_value':cv});count['critical']+=1
  for j,r in enumerate(rows):
   z=I[r['id'],block];d=ds[j][mask[:,j]];a=b=math.nan
   if not elig[j]:status='insufficient_support'
   elif constant[j]:status='constant';a=b=delta[j]
   elif not nondeg[j] or not math.isfinite(cv):status='unresolved'
   else:status='resolved';a=delta[j]-cv*sd[j];b=delta[j]+cv*sd[j]
   assert z['status']==status and (z['primary']=='True')==(block==max(6,t[1]))
   fields('interval',z,{'n':n[j],'valid_draws':valid[j],'delta':delta[j],'bootstrap_sd':sd[j],'nominal_lo':lo[j] if elig[j] else math.nan,'nominal_hi':hi[j] if elig[j] else math.nan,'simultaneous_lo':a,'simultaneous_hi':b,'wins':sum(d<0),'ties':sum(d==0),'losses':sum(d>0)})
   count['intervals']+=1
assert count['paired_keys']==len(PL)==32341 and count['intervals']==len(I)==1665 and count['critical']==len(crit)==30
print(dict(count));print(dict(err));print('PASS')
