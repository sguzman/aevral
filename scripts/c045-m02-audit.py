"""Independent prediction replay; no outcome access."""
import csv,sys,pathlib,collections,math
p,o=map(pathlib.Path,sys.argv[1:3])
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def idx(rs,fn):
 d={fn(r):r for r in rs};assert len(d)==len(rs);return d
def task(r):return r['target'],r['horizon']
def ck(a,b):
 assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-12,(a,b)
D=collections.defaultdict(dict)
for r in read(p/'point-predictions.csv'):
 k=(*task(r),r['family'],r['recipe']);d=r['origin_et_month'];assert d not in D[k];D[k][d]=float(r['prediction_pp'])
for r in read(pathlib.Path('results/C044/m01/predictions.csv')):
 if r['fold']!='assessment':continue
 k=(*task(r),'wavelet',r['recipe']);d=r['origin_et_month'];assert d not in D[k];D[k][d]=float(r['prediction_pp'])
M=collections.defaultdict(list)
for r in read(pathlib.Path('results/C045/m00/membership.csv')):
 M[*task(r),r['component_family'],r['component_recipe']].append(((*task(r),r['source_family'],r['source_recipe']),int(r['num'])/int(r['den'])))
assert len(M)==40 and sum(map(len,M.values()))==324
C=idx(read(o/'components.csv'),lambda r:(*task(r),r['family'],r['recipe'],r['origin_et_month']))
B=collections.defaultdict(dict)
prior=idx(read(pathlib.Path('results/C040/m01/ensemble-predictions.csv')),lambda r:(*task(r),r['ensemble'],r['origin_et_month']))
for k,m in M.items():
 ck(math.fsum(w for _,w in m),1.)
 dates=set.intersection(*(set(D[s]) for s,_ in m))
 if k[2]=='base':assert dates=={x[3] for x in prior if x[:3]==(*k[:2],k[3])}
 for d in dates:
  v=math.fsum(D[s][d]*w for s,w in m);ck(v,float(C.pop((*k,d))['prediction_pp']));B[k][d]=v
  if k[2]=='base':ck(v,float(prior[*k[:2],k[3],d]['prediction_pp']))
assert not C
W=collections.defaultdict(dict)
for r in read(pathlib.Path('results/C045/m01/weights.csv')):
 if r['fit_id']=='FINAL':
  k=(*task(r),r['pool']);assert r['family'] not in W[k];W[k][r['family']]=float(r['weight'])
S=idx(read(pathlib.Path('results/C045/m01/selected.csv')),lambda r:(*task(r),r['pool']))
assert len(W)==len(S)==40 and set(W)==set(S) and all(r['status']=='passed' for r in S.values())
P=idx(read(o/'ensemble-predictions.csv'),lambda r:(*task(r),r['ensemble'],r['origin_et_month']))
support=idx(read(o/'support.csv'),lambda r:(*task(r),r['ensemble']))
count=0
for k,w in W.items():
 assert set(w)=={'base','augmentation'} and all(v>=0 for v in w.values());ck(math.fsum(w.values()),1.)
 base,aug=k[2].rsplit('_',1);a=B[*k[:2],'base',base];b=B[*k[:2],'augmentation',aug]
 dates=set(a)&set(b)
 for mode,x in [('equal',.5),('stack',w['base'])]:
  g=(*k[:2],k[2]+'_'+mode);assert int(support.pop(g)['n'])==len(dates)
  for d in dates:
   ck(math.fsum([x*a[d],(1-x)*b[d]]),float(P.pop((*g,d))['prediction_pp']));count+=1
assert not P and not support
print('PASS',80,count)
