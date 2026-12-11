"""Score the locked C037 residual distributions; no model fitting."""
import csv,math,sys,pathlib,collections,statistics
from statistics import NormalDist
root=pathlib.Path(sys.argv[1]);prior=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
N=NormalDist();groups=collections.defaultdict(lambda:collections.defaultdict(list))
points=read(root/'point-predictions.csv');assert len(points)==4728
for r in points:
 k=(r['target'],int(r['horizon']),r['fold'],r['recipe'])
 assert r['recipe'] in ('cpi_ridge10','zero') and r['stage'] in ('inner','outer')
 groups[k][r['stage']].append(r)
assert len(groups)==60
keys=lambda r:(r['target'],int(r['horizon']),r['fold'],r['origin'])
base={keys(r):r for r in read(prior) if r['recipe']=='cpi_ridge10'}
assert len(base)==840
cal=read(pathlib.Path('results/C037/m00/calibration-keys.csv'))
expected={(r['target'],int(r['horizon']),r['fold'],r['inner_cutoff'],r['origin'],r['available']) for r in cal}
assert len(expected)==1524
outercut={'D1':'2012-01-01','D2':'2015-01-01','D3':'2017-01-01'}
rows=[];params=[];buckets=collections.defaultdict(list);seen=set();maxparity=0.
for (t,h,f,recipe),g in sorted(groups.items()):
 inner=g['inner'];outer=g['outer'];cut=outercut[f]
 assert 36<=len(inner)<=59 and len(outer)==(36 if f=='D1' else 24)
 assert len({r['origin'] for r in inner})==len(inner)
 for r in inner:
  assert (t,h,f,r['cutoff'],r['origin'],r['available']) in expected
  assert r['cutoff']<cut and r['available']<=cut
 residual=sorted(float(r['actual_pp'])-float(r['prediction_pp']) for r in inner);n=len(residual)
 mu=statistics.mean(residual);sd=max(.001,statistics.stdev(residual))
 pairhalf=sum((2*i-n+1)*v for i,v in enumerate(residual))/(n*n)
 params.append([t,h,f,recipe,n,mu,sd,pairhalf])
 for r in outer:
  k=keys(r);assert (k,recipe) not in seen;seen.add((k,recipe))
  assert r['cutoff']==cut and k in base
  y=float(r['actual_pp']);p=float(r['prediction_pp'])
  assert math.isfinite(y) and math.isfinite(p) and abs(y-float(base[k]['actual_pp']))<1e-12
  if recipe=='zero':assert p==0
  else:
   d=abs(p-float(base[k]['prediction_pp']));assert d<1e-12;maxparity=max(maxparity,d)
  for dist in ('empirical','gaussian'):
   if dist=='empirical':
    q=lambda a:p+residual[max(0,min(n-1,math.ceil(a*n)-1))]
    p0=sum(p+v>0 for v in residual)/n;p2=sum(p+v>=.2 for v in residual)/n
    crps=sum(abs(p+v-y) for v in residual)/n-pairhalf
   else:
    loc=p+mu;q=lambda a:loc+sd*N.inv_cdf(a)
    p0=N.cdf(loc/sd);p2=N.cdf((loc-.2)/sd)
    z=(y-loc)/sd;crps=sd*(z*(2*N.cdf(z)-1)+2*N.pdf(z)-1/math.sqrt(math.pi))
   assert crps>=-1e-12 and 0<=p0<=1 and 0<=p2<=1
   crps=max(0.,crps);events=[int(y>0),int(y>=.2)]
   vals=[];iv=[]
   for level in (.5,.8,.95):
    lo=q((1-level)/2);hi=q((1+level)/2);assert lo<=hi
    cov=int(lo<=y<=hi);vals.extend([lo,hi,cov]);iv.extend([cov,hi-lo])
   b0=(p0-events[0])**2;b2=(p2-events[1])**2
   ac0=int((p0>=.5)==bool(events[0]));ac2=int((p2>=.5)==bool(events[1]))
   rows.append([t,h,f,r['origin'],recipe,dist,n,p,y,p0,p2,*events,crps,b0,b2,ac0,ac2,*vals])
   for fold in (f,'ALL'):
    buckets[t,h,fold,recipe,dist].append([crps,b0,b2,ac0,ac2,*iv,p0,p2,*events])
assert len(seen)==1680 and len(rows)==3360 and len(params)==60 and len(buckets)==160
metrics=[];bins=[]
for k,v in sorted(buckets.items()):
 n=len(v);assert n==({'D1':36,'D2':24,'D3':24,'ALL':84}[k[2]])
 means=[statistics.mean(x[i] for x in v) for i in range(11)]
 metrics.append([*k,n,*means])
 for name,pi,ei in [('positive',11,13),('ge_point2',12,14)]:
  for j in range(5):
   q=[x for x in v if min(4,int(x[pi]*5))==j]
   bins.append([*k,name,j,len(q),statistics.mean(x[pi] for x in q) if q else '',statistics.mean(x[ei] for x in q) if q else ''])
assert len(bins)==1600
write('distribution-parameters.csv',['target','horizon','fold','recipe','n_calibration','residual_mean','residual_sd','empirical_pair_half'],params)
write('probabilistic-predictions.csv',['target','horizon','fold','origin','recipe','distribution','n_calibration','point_pp','actual_pp','p_positive','p_ge_point2','event_positive','event_ge_point2','crps','brier_positive','brier_ge_point2','accuracy_positive','accuracy_ge_point2']+[f'{a}{l}' for l in (50,80,95) for a in ('lo','hi','covered')],rows)
write('probabilistic-metrics.csv',['target','horizon','fold','recipe','distribution','n','crps','brier_positive','brier_ge_point2','accuracy_positive','accuracy_ge_point2']+[f'{a}{l}' for l in (50,80,95) for a in ('coverage','width')],metrics)
write('calibration-bins.csv',['target','horizon','fold','recipe','distribution','event','bin','n','mean_probability','event_frequency'],bins)
print('PASS',len(points),len(rows),len(metrics),len(bins),'max outer ridge parity',maxparity)
