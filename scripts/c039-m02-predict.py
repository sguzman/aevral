"""C039 final distribution forecasts only. No assessment outcomes accepted."""
import csv,math,statistics,collections,pathlib,sys
from statistics import NormalDist
root=pathlib.Path(sys.argv[1]);stage=pathlib.Path(sys.argv[2]);batch=pathlib.Path(sys.argv[3]);out=pathlib.Path(sys.argv[4])
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
N=NormalDist();groups=collections.defaultdict(list)
cal=read(root/'point-predictions.csv')
assert len(cal)==1016
expected={(r['target'],r['horizon'],r['inner_cutoff'],r['origin'],r['available']) for r in read(pathlib.Path('results/C039/m02-support/calibration-keys.csv'))}
assert len(expected)==508
seen=set()
for r in cal:
 k=(r['target'],r['horizon'],r['recipe']);q=(r['target'],r['horizon'],r['cutoff'],r['origin'],r['available'])
 assert r['stage']=='inner' and r['fold']=='FINAL' and q in expected and r['recipe'] in ('zero','cpi_ridge10')
 assert (q,r['recipe']) not in seen;seen.add((q,r['recipe']))
 y=float(r['actual_pp']);p=float(r['prediction_pp']);assert math.isfinite(y) and math.isfinite(p)
 if r['recipe']=='zero':assert p==0.
 groups[k].append(y-p)
assert len(groups)==20 and len(seen)==1016
outer=collections.defaultdict(list)
for path in [stage/'reused-predictions.csv',stage/'deterministic-predictions.csv',batch/'assessment-predictions.csv']:
 for r in read(path):
  assert 'actual_pp' not in r
  if (r['family'],r['recipe']) in [('b01','zero'),('m01','cpi_ridge10')]:
   outer[r['target'],r['horizon'],r['recipe']].append(r)
assert set(outer)==set(groups)
rows=[];params=[];resids=[];seen=set()
for (t,h,recipe),g in sorted(groups.items()):
 residual=sorted(g);n=len(residual)
 assert n=={1:59,3:57,6:54,12:48,24:36}[int(h)]
 mu=statistics.mean(residual);sd=max(.001,statistics.stdev(residual))
 pairhalf=sum((2*i-n+1)*v for i,v in enumerate(residual))/(n*n)
 params.append([t,h,recipe,n,mu,sd,pairhalf])
 for i,v in enumerate(residual):resids.append([t,h,recipe,i,v])
 assert len(outer[t,h,recipe])=={1:68,3:66,6:63,12:57,24:45}[int(h)]
 for r in sorted(outer[t,h,recipe],key=lambda x:x['origin_et_month']):
  origin=r['origin_et_month'];assert origin>='2021-01' and (t,h,recipe,origin) not in seen;seen.add((t,h,recipe,origin))
  p=float(r['prediction_pp']);assert math.isfinite(p)
  if recipe=='zero':assert p==0.
  for dist in ('empirical','gaussian'):
   if dist=='empirical':
    q=lambda a:p+residual[max(0,min(n-1,math.ceil(a*n)-1))]
    p0=sum(p+v>0 for v in residual)/n;p2=sum(p+v>=.2 for v in residual)/n
   else:
    loc=p+mu;q=lambda a:loc+sd*N.inv_cdf(a)
    p0=N.cdf(loc/sd);p2=N.cdf((loc-.2)/sd)
   vals=[]
   for level in (.5,.8,.95):
    lo=q((1-level)/2);hi=q((1+level)/2);assert lo<=hi;vals.extend([lo,hi])
   assert 0<=p0<=1 and 0<=p2<=1
   rows.append([t,h,origin,recipe,dist,n,p,p0,p2,*vals])
assert len(seen)==1196 and len(rows)==2392 and len(params)==20 and len(resids)==1016
write('distribution-parameters.csv',['target','horizon','recipe','n_calibration','residual_mean','residual_sd','empirical_pair_half'],params)
write('residuals.csv',['target','horizon','recipe','index','residual'],resids)
write('probabilistic-predictions.csv',['target','horizon','origin_et_month','recipe','distribution','n_calibration','point_pp','p_positive','p_ge_point2']+[f'{a}{l}' for l in (50,80,95) for a in ('lo','hi')],rows)
print('PASS',len(cal),len(params),len(rows),'assessment prediction only; no scores')
