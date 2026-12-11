import csv,sys,pathlib,collections,math,hashlib
p,t,o=map(pathlib.Path,sys.argv[1:4]);o.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def g(r):return tuple(r[k] for k in ('target','horizon','family','recipe'))
def k(r):return (r['target'],r['horizon'],r['fold'],r['origin'])
cohort=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert hashlib.sha256(cohort.read_bytes()).hexdigest()=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert hashlib.sha256(t.read_bytes()).hexdigest()=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
labels={(r['target'],r['reference_month']):r for r in read(t)}
keys={}
for r in read(cohort):
 if r['partition']!='development':continue
 l=labels[r['target'],r['reference_month']]
 assert l['status']=='matched' and l['conservative_available_et_date']==r['target_available_et_date']
 key=(r['target'],r['horizon'],r['development_fold'],r['origin_et_month'])
 assert key not in keys
 keys[key]=(float(l['index_derived_mom_pp']),r['target_available_et_date'])
assert len(keys)==840 and sum(d<'2021-01-01' for _,d in keys.values())==838
D=collections.defaultdict(dict)
for r in read(p/'matched-development.csv'):
 key=k(r);group=g(r);y,d=keys[key];pred=float(r['prediction_pp'])
 assert key not in D[group] and math.isfinite(pred) and abs(float(r['actual_pp'])-y)<1e-12
 D[group][key]=pred
assert len(D)==2040 and sum(map(len,D.values()))==171360
assert all(set(v)=={k for k in keys if k[:2]==g[:2]} for g,v in D.items())
roster=read(pathlib.Path('campaigns/038-inflation-tournament/C039-execution-roster.csv'))
assert len(roster)==209
with (o/'eligibility.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['target','horizon','family','recipe','eligible','mature_n','reason'])
 for r in roster:
  group=g(r);v=D.get(group,{})
  n=sum(keys[k][1]<'2021-01-01' for k in v)
  w.writerow([*group,int(n>=60),n,'exact_identity' if n>=60 else 'missing_exact_identity_or_support'])
with (o/'mature-errors.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['target','horizon','family','recipe','fold','origin','available_date','error_pp'])
 for group in sorted({g(r) for r in roster}&D.keys()):
  for key,pred in sorted(D[group].items()):
   y,d=keys[key]
   if d<'2021-01-01':w.writerow([*group,*key[2:],d,format(pred-y,'.17g')])
print('PASS',len(keys),838,len(D),sum(g(r) in D for r in roster),'zero assessment joins')
