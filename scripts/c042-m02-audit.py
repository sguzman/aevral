import csv,sys,pathlib,math,collections
p,o=map(pathlib.Path,sys.argv[1:3]);lock=pathlib.Path('campaigns/042-inflation-stacking')
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def task(r):return r['target'],r['horizon']
fam=collections.defaultdict(dict)
for r in read(lock/'pools.csv'):
 k=(*task(r),r['component_family']);v=int(r['within_family_num'])/int(r['within_family_den']);assert r['recipe'] not in fam[k] or fam[k][r['recipe']]==v;fam[k][r['recipe']]=v
expected=collections.defaultdict(dict)
for k,m in fam.items():
 assert abs(math.fsum(m.values())-1)<1e-12
 expected[(*k[:2],'family_'+k[2])]={(*k[:2],k[2],r):v for r,v in m.items()}
selected={(*task(r),r['pool']):r for r in read(pathlib.Path('results/C042/m01/selected.csv'))}
for r in read(pathlib.Path('results/C042/m01/weights.csv')):
 if r['fit_id']!='FINAL':continue
 t=task(r);pool=r['pool'];f=r['family'];s=selected[(*t,pool)];assert s['status']=='passed' and s['lambda']==r['lambda']
 for recipe,v in fam[(*t,f)].items():expected[(*t,'stack_'+pool)][(*t,f,recipe)]=float(r['weight'])*v
mem=collections.defaultdict(dict)
for r in read(lock/'membership.csv'):
 e=(*task(r),r['ensemble']);g=(*task(r),r['family'],r['recipe']);assert g not in mem[e];mem[e][g]=float(r['weight'])
assert set(mem)==set(expected) and len(mem)==134
for e,m in mem.items():
 assert set(m)==set(expected[e]) and abs(math.fsum(m.values())-1)<1e-12
 assert all(abs(v-expected[e][g])<1e-15 for g,v in m.items())
pred=collections.defaultdict(dict)
for r in read(p/'point-predictions.csv'):
 g=(*task(r),r['family'],r['recipe']);origin=r['origin_et_month'];assert origin not in pred[g];pred[g][origin]=float(r['prediction_pp'])
keys=collections.defaultdict(set)
for r in read(lock/'assessment-keys.csv'):
 e=(*task(r),r['ensemble']);origin=r['origin_et_month'];assert origin not in keys[e];keys[e].add(origin)
out={}
for e,m in mem.items():
 assert keys[e]==set.intersection(*(set(pred[g]) for g in m))
 for x in keys[e]:out[(*e,x)]=math.fsum(v*pred[g][x] for g,v in m.items())
seen=set();err=0.
for r in read(o/'ensemble-predictions.csv'):
 k=(*task(r),r['ensemble'],r['origin_et_month']);assert k not in seen;seen.add(k);v=float(r['prediction_pp']);d=abs(v-out[k]);assert math.isfinite(v) and d<=1e-12;err=max(err,d)
assert seen==set(out) and len(seen)==7709
print(f'PASS 134 493 {len(seen)} max_error={err:.17g}')
