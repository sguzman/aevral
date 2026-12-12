"""C045 development-only support and error staging, no assessment join."""
import csv,sys,pathlib,collections,math,hashlib
from statistics import fmean
d,o=map(pathlib.Path,sys.argv[1:3]);o.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def idx(rows,fields):
 x={tuple(r[k] for k in fields):r for r in rows};assert len(x)==len(rows);return x
def write(name,header,rows):
 with (o/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
co=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert sha(co)=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
C=idx([r for r in read(co) if r['partition']=='development'],['target','horizon','development_fold','origin_et_month'])
assert len(C)==840
K={k:r['target_available_et_date'] for k,r in C.items() if r['target_available_et_date']<'2021-01-01'}
assert len(K)==838
Y={}
for r in read(pathlib.Path('results/C044/m01/training.csv')):
 if r['fold']!='assessment':continue
 k=(r['target'],r['horizon'],r['origin_et_month'])
 if not any((k[0],k[1],f,k[2]) in K for f in ('D1','D2','D3')):continue
 assert k not in Y;Y[k]=float(r['actual_pp'])
assert len(Y)==838
E=idx(read(d/'mature-errors.csv'),['target','horizon','family','recipe','fold','origin'])
assert all((k[0],k[1],k[4],k[5]) in K and r['available_date']==K[k[0],k[1],k[4],k[5]] for k,r in E.items())
P=idx([r for r in read(pathlib.Path('results/C044/m01/predictions.csv')) if r['fold']!='assessment'],['target','horizon','fold','origin_et_month','recipe'])
assert len(P)==7560
assert {k[:4] for k in P}==set(C)
lock=pathlib.Path('campaigns/042-inflation-stacking')
pools=collections.defaultdict(lambda:collections.defaultdict(list))
for r in read(lock/'pools.csv'):
 assert r['within_family_num']=='1';pools[r['target'],r['horizon'],r['pool']][r['component_family']].append((r['recipe'],int(r['within_family_den'])))
assert len(pools)==20
assert len({(*k[:2],f) for k,m in pools.items() for f in m})==114
assert all(all(n==len(v) for _,n in v) for m in pools.values() for v in m.values())
errors=[];poolrows=[];members=[]
for task in sorted({k[:2] for k in K}):
 for base in ('all_families','classical_families'):
  m=pools[*task,base]
  for f,rs in sorted(m.items()):
   for recipe,n in rs:members.append((*task,'base',base,f,recipe,1,len(m)*n))
  for k,date in sorted(K.items()):
   if k[:2]!=task:continue
   vals=[fmean(float(E[*task,f,recipe,*k[2:]]['error_pp']) for recipe,_ in rs) for f,rs in sorted(m.items())]
   v=fmean(vals);assert math.isfinite(v)
   errors.append((*task,'base',base,*k[2:],date,format(v,'.17g')))
  for aug in ('wave','raw'):
   pool=base+'_'+aug
   poolrows.extend([(*task,pool,'base',base,1,1),(*task,pool,'augmentation',aug,1,1)])
 for aug,prefix in [('wave','haar5'),('raw','raw5')]:
  for lam in (1,10):members.append((*task,'augmentation',aug,'wavelet',f'{prefix}_l{lam}',1,2))
  for k,date in sorted(K.items()):
   if k[:2]!=task:continue
   y=Y[*task,k[3]]
   v=fmean(float(P[*k,f'{prefix}_l{lam}']['prediction_pp'])-y for lam in (1,10))
   assert math.isfinite(v);errors.append((*task,'augmentation',aug,*k[2:],date,format(v,'.17g')))
assert len(errors)==3352 and len(poolrows)==80
S=read(lock/'schedule.csv');F=read(lock/'fit-keys.csv')
assert len(S)==30 and sum(r['fit_id']!='FINAL' and r['status']=='eligible' for r in S)==16
for r in F:
 k=r['target'],r['horizon'],r['fold'],r['origin'];assert K[k]==r['available_date']
for r in S:
 g=r['target'],r['horizon'];cut=r['cutoff'];fit=r['fit_id']
 expected={k for k,date in K.items() if k[:2]==g and date<cut and k[3]+'-01'<cut}
 valid={k for k in K if k[:2]==g and k[2]==fit} if fit!='FINAL' else set()
 for role,ks,n in [('train',expected,r['train_n']),('validation',valid,r['validation_n'])]:
  actual={(x['target'],x['horizon'],x['fold'],x['origin']) for x in F if (x['target'],x['horizon'])==g and x['fit_id']==fit and x['role']==role}
  assert len(ks)==int(n) and (actual==ks or (r['status']!='eligible' and not actual))
write('mature-errors.csv',['target','horizon','family','recipe','fold','origin','available_date','error_pp'],errors)
write('pools.csv',['target','horizon','pool','component_family','recipe','within_family_num','within_family_den'],poolrows)
write('membership.csv',['target','horizon','component_family','component_recipe','source_family','source_recipe','num','den'],members)
for name in ('schedule.csv','fit-keys.csv'):(o/name).write_bytes((lock/name).read_bytes())
print('PASS 838 3352 40 16 360',len(members),'zero assessment joins zero fits')
