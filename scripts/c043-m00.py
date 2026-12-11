"""C043 M00: audit origin-vintage regime features; never read target values."""
import csv,sys,pathlib,collections,math,statistics,hashlib
from decimal import Decimal,localcontext
b,v,out=map(pathlib.Path,sys.argv[1:4]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def key(r):return r['target'],r['horizon'],r['origin_et_month']
def mi(s):return int(s[:4])*12+int(s[5:7])-1
def fmt(m):return f'{m//12:04d}-{m%12+1:02d}'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
co=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert sha(co)=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert sha(v)=='134daebe433b2a3a4388e1ee660cd072c866e8d41920f808f0db1370c2d979b3'
cohort={key(r):r for r in read(co) if r['partition']=='assessment' or (r['partition']=='development' and r['target_available_et_date']<'2021-01-01')}
assert len(cohort)==1436
features={}
for filename,partition in [('preassessment.csv','development'),('assessment-features.csv','assessment')]:
 with (b/filename).open(newline='') as f:
  reader=csv.DictReader(f)
  if partition=='assessment':assert 'actual_pp' not in reader.fieldnames
  for r in reader:
   if r['partition']!=partition or key(r) not in cohort:continue
   k=key(r);assert k not in features and all(r[a]==x for a,x in cohort[k].items())
   features[k]=[r['lag'+str(j)] for j in range(2,14)]
assert set(features)==set(cohort)
prior={(r['target'],r['horizon'],r['origin']):r for r in read(pathlib.Path('results/C037/m00/slice-membership.csv'))}
assert len(prior)==840
wanted={(k[0].split('_')[0],mi(k[2])-1) for k in cohort}
levels=collections.defaultdict(dict);count=0
with v.open(newline='') as f:
 for r in csv.DictReader(f):
  t=mi(r['reference_month']);m=mi(r['vintage_month']);assert t<m and r['conservative_available_et_date']==fmt(m+1)+'-01';count+=1
  if (r['series'],m) not in wanted:continue
  k=r['series'],m;assert t not in levels[k];levels[k][t]=Decimal(r['index_level'])
assert count==491790
rows=[];support=collections.Counter();checks=0
for k,r in sorted(cohort.items()):
 target,h,origin=k;o=mi(origin);hist=levels[target.split('_')[0],o-1];assert r['source_vintage']==fmt(o-1)
 vals=[]
 with localcontext() as ctx:
  ctx.prec=40
  for j,s in zip(range(2,14),features[k]):
   t=o-j
   x=float(100*(hist[t]/hist[t-1]-1)) if t in hist and t-1 in hist else None
   assert (x is None)==(s=='')
   if x is not None:assert math.isfinite(x) and math.isclose(float(s),x,abs_tol=1e-12,rel_tol=1e-12)
   vals.append(float(s) if s else None);checks+=1
 assert ''.join('1' if x is not None else '0' for x in vals)==r['lag_mask_newest_first']
 x=vals[0];level='missing' if x is None else 'negative' if x<0 else 'low' if x<.2 else 'high'
 if r['partition']=='development':
  pr=prior[k];assert pr['regime']==level and pr['fold']==r['development_fold']
  if x is not None:assert math.isclose(float(pr['lag2_pp']),x,abs_tol=1e-12,rel_tol=1e-12)
  else:assert pr['lag2_pp']==''
 sd=statistics.stdev(vals) if all(y is not None for y in vals) else None
 vol='missing' if sd is None else 'low' if sd<.2 else 'high'
 rows.append([*k,r['partition'],r['development_fold'],r['target_available_et_date'],r['source_vintage'],'' if x is None else format(x,'.17g'),'' if sd is None else format(sd,'.17g'),level,vol])
 for scheme,reg in [('level',level),('volatility',vol)]:support[target,h,r['partition'],scheme,reg]+=1
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
write('regime-keys.csv',['target','horizon','origin','partition','fold','target_available_et_date','source_vintage','lag2_pp','volatility12_pp','level','volatility'],rows)
write('support.csv',['target','horizon','partition','scheme','regime','n'],[(*k,n) for k,n in sorted(support.items())])
assert sum(r[3]=='development' for r in rows)==838 and sum(r[3]=='assessment' for r in rows)==598
assert checks==17232
print('PASS 838 598 17232 zero assessment outcomes zero fits')
