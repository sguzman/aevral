import csv,sys,pathlib,math,collections
p,o=map(pathlib.Path,sys.argv[1:3]);lock=pathlib.Path('campaigns/043-inflation-regimes')
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def task(r):return r['target'],r['horizon']
def idx(rows,fields):
 d={tuple(r[k] for k in fields):r for r in rows};assert len(d)==len(rows);return d
pool=collections.defaultdict(list)
for r in read(pathlib.Path('campaigns/042-inflation-stacking/pools.csv')):pool[*task(r),r['pool']].append(r)
vec=idx(read(pathlib.Path('results/C043/m01/vectors.csv')),['target','horizon','pool','scheme','regime'])
weights=idx(read(pathlib.Path('results/C043/m01/weights.csv')),['target','horizon','pool','scheme','regime','family'])
expected={}
for k in vec:
 t,h,pl,scheme,reg=k;e=(t,h,scheme+'_'+pl,reg)
 expected[e]={(t,h,r['component_family'],r['recipe']):float(weights[*k,r['component_family']]['weight'])*int(r['within_family_num'])/int(r['within_family_den']) for r in pool[t,h,pl]}
mem=collections.defaultdict(dict)
for r in read(lock/'membership.csv'):
 e=(*task(r),r['scheme']+'_'+r['pool'],r['regime']);g=(*task(r),r['family'],r['recipe']);assert g not in mem[e];mem[e][g]=float(r['weight'])
assert set(mem)==set(expected) and len(mem)==160
for e,m in mem.items():
 assert set(m)==set(expected[e]) and abs(math.fsum(m.values())-1)<1e-12
 assert all(abs(v-expected[e][g])<1e-15 for g,v in m.items())
pred=collections.defaultdict(dict)
for r in read(p/'point-predictions.csv'):
 g=(*task(r),r['family'],r['recipe']);x=r['origin_et_month'];assert x not in pred[g];pred[g][x]=float(r['prediction_pp'])
regimes=idx([r for r in read(pathlib.Path('results/C043/m00/regime-keys.csv')) if r['partition']=='assessment'],['target','horizon','origin'])
equal=collections.defaultdict(set)
for r in read(pathlib.Path('results/C040/m00/ensemble-keys.csv')):equal[*task(r),r['ensemble']].add(r['origin_et_month'])
keys=collections.defaultdict(set);out={};counts=collections.Counter()
for r in read(lock/'assessment-keys.csv'):
 t,h=task(r);e=(t,h,r['ensemble']);scheme,pl=e[2].split('_',1);x=r['origin_et_month'];reg='all' if scheme=='global' else regimes[t,h,x][scheme]
 assert reg==r['regime'] and r['status']==vec[t,h,pl,scheme,reg]['status'];counts[r['status']]+=1
 assert x not in keys[e];keys[e].add(x);m=mem[*e,reg];out[*e,x]=math.fsum(v*pred[g][x] for g,v in m.items())
for e,m in mem.items():
 scheme,pl=e[2].split('_',1);assert keys[e[:3]]==set.intersection(*(set(pred[g]) for g in m))==equal[*e[:2],pl]
assert dict(counts)=={"global":1034,"local":1511,"fallback":181,"global_equivalent":376}
seen=set();err=0.
for r in read(o/'ensemble-predictions.csv'):
 k=(*task(r),r['ensemble'],r['origin_et_month']);assert k not in seen;seen.add(k);v=float(r['prediction_pp']);d=abs(v-out[k]);assert math.isfinite(v) and d<=1e-12;err=max(err,d)
assert seen==set(out) and len(seen)==3102
print(f'PASS 60 160 2272 {len(seen)} max_error={err:.17g}')
