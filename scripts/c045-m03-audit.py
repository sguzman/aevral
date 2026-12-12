"""Independent C045 outcome join, loss and direct-index bootstrap replay."""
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
rows=read(p/'point-predictions.csv')
for r in read(pathlib.Path('results/C040/m01/ensemble-predictions.csv')):
 r['family']='ensemble';r['recipe']=r['ensemble'];rows.append(r)
for r in read(pathlib.Path('results/C041/m02/ensemble-predictions.csv')):
 r['family']='diversity';r['recipe']=r['ensemble'];rows.append(r)
for r in read(pathlib.Path('results/C042/m02/ensemble-predictions.csv')):
 r['family']='stacking';r['recipe']=r['ensemble'];rows.append(r)
for r in read(pathlib.Path('results/C043/m02/ensemble-predictions.csv')):
 r['family']='regime';r['recipe']=r['ensemble'];rows.append(r)
dup=collections.defaultdict(list)
for r in read(pathlib.Path('results/C044/m01/predictions.csv')):
 if r['fold']!='assessment':continue
 r['family']='wavelet'
 if r['recipe'] in ('component_l1','component_l10'):
  dup[group(r)].append(float(r['prediction_pp'])-actual[key(r)])
 else:rows.append(r)
dm=index(read(s/'duplicate-metrics.csv'),group)
assert len(dm)==len(dup)==20
for g,es in dup.items():
 fields('duplicate',dm[g],{'n':len(es),'mae_pp':mean(map(abs,es)),'rmse_pp':math.sqrt(mean(e*e for e in es)),'bias_pp':mean(es)})
 count['duplicate_metrics']+=1
for r in read(pathlib.Path('results/C045/m02/ensemble-predictions.csv')):
 r['family']='hybrid';r['recipe']=r['ensemble'];rows.append(r)
for r in read(pathlib.Path('results/C045/m02/components.csv')):
 if r['family']=='augmentation':rows.append(r)
for r in rows:
 g=group(r);o=r['origin_et_month'];y=actual[key(r)];pred=float(r['prediction_pp']);e=pred-y
 assert o not in point[g] and math.isfinite(e)
 point[g][o]=e;loss[(*g[:2],'point','absolute_error',*g[2:])][o]=abs(e);count['point']+=1
assert count['point']==39041 and len(point)==713
cm=collections.defaultdict(set);fm=collections.defaultdict(set);oc=collections.defaultdict(set)
for r in read(p/'common-keys.csv'):oc[key(r)[:2]].add(key(r)[2])
for r in read(pathlib.Path('results/C045/m03-lock/common-keys.csv')):cm[key(r)[:2]].add(key(r)[2])
assert sum(map(len,cm.values()))==436
for t in cm:assert cm[t]==set.intersection(*(set(v) for g,v in point.items() if g[:2]==t))
support=index(read(pathlib.Path('results/C045/m03-lock/support.csv')),group)
assert set(support)==set(point)
for g,v in point.items():assert int(support[g]['n'])==len(v)
for k in actual:fm[k[:2]].add(k[2])
metrics=index(read(s/'point-metrics.csv'),lambda r:(group(r),r['scope']));rankgroups=collections.defaultdict(list)
for g,v in point.items():
 scopes={'available':set(v),'common':cm[g[:2]],'original_common_available':set(v)&oc[g[:2]]}
 if set(v)==fm[g[:2]]:scopes['complete']=set(v)
 for scope,keys in scopes.items():
  es=[v[o] for o in sorted(keys)];r=metrics[g,scope];fields('point_metric',r,{'n':len(es),'mae_pp':mean(map(abs,es)),'rmse_pp':math.sqrt(mean(e*e for e in es)),'bias_pp':mean(es)})
  if scope not in ('common','complete') or g[2]=='augmentation':assert r['rank']==''
  else:rankgroups[g[:2],scope].append(r)
  count['point_metrics']+=1
assert count['point_metrics']==len(metrics)==2591
for rows in rankgroups.values():
 for r in rows:assert int(float(r['rank']))==1+sum(float(q['mae_pp'])<float(r['mae_pp']) for q in rows)
lock=pathlib.Path('results/C045/m03-lock');C=read(lock/'contrasts.csv');K=collections.defaultdict(set)
for r in read(lock/'contrast-keys.csv'):K[r['id']].add(r['origin_et_month'])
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
assert count['paired_keys']==len(PL)==246416 and count['intervals']==len(I)==15432 and count['critical']==len(crit)==30
print(dict(count));print(dict(err));print('PASS')
