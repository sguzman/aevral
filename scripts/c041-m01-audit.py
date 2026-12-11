import csv,sys,math,collections,statistics,pathlib,itertools
p,o=map(pathlib.Path,sys.argv[1:3])
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
tasks=collections.defaultdict(lambda:collections.defaultdict(dict))
for r in read(p):
 t=r['target'],r['horizon'];g=r['family'],r['recipe'];k=r['fold'],r['origin']
 assert k not in tasks[t][g] and r['available_date']<'2021-01-01'
 tasks[t][g][k]=float(r['error_pp'])
pairs={};members={};mean=statistics.fmean
def mae(a):return mean(map(abs,a))
def ck(x,y):
 assert (math.isnan(x) and math.isnan(y)) or abs(x-y)<=1e-12,(x,y)
for t,models in sorted(tasks.items()):
 ids=sorted(models);keys=sorted(models[ids[0]])
 assert len(keys)>=60 and all(set(models[g])==set(keys) for g in ids)
 v={g:[models[g][k] for k in keys] for g in ids}
 scores={}
 for a,b in itertools.combinations(ids,2):
  x,y=v[a],v[b];c=statistics.covariance(x,y)
  r=statistics.correlation(x,y) if len(set(x))>1 and len(set(y))>1 else math.nan
  vals=(r,c,mae([(u+w)/2 for u,w in zip(x,y)]),mae(x),mae(y),mean(u*u for u in x),mean(w*w for w in y))
  scores[a,b]=vals;pairs[(*t,*a,*b)]=(len(keys),vals)
 for name,col,cross in [('correlation_pair',0,False),('covariance_pair',1,False),('accuracy_pair',2,False),('cross_family_pair',2,True)]:
  options=[(val[col],a,b) for (a,b),val in scores.items() if math.isfinite(val[col]) and (not cross or a[0]!=b[0])]
  best=min(options)
  members[(*t,name)]=set(best[1:])
 greedy=[min(ids,key=lambda g:(mae(v[g]),g))]
 for size in range(2,9):
  g=min((g for g in ids if g not in greedy),key=lambda g:(mae([mean(z) for z in zip(*(v[x] for x in [*greedy,g]))]),g))
  greedy.append(g)
  if size in (3,5,8):members[(*t,'greedy'+str(size))]=set(greedy)
seen=set()
for r in read(o/'pairs.csv'):
 k=tuple(r[x] for x in ('target','horizon','family_a','recipe_a','family_b','recipe_b'));assert k not in seen;seen.add(k)
 n,v=pairs[k];assert int(r['n'])==n
 for x,y in zip(('correlation','covariance','pair_mae','mae_a','mae_b','mse_a','mse_b'),v):ck(float(r[x]),y)
assert seen==set(pairs)
actual=collections.defaultdict(set)
for r in read(o/'membership.csv'):
 e=r['target'],r['horizon'],r['ensemble'];g=r['family'],r['recipe'];assert g not in actual[e]
 assert int(r['weight_num'])==1 and int(r['weight_den'])==len(members[e]);actual[e].add(g)
assert actual==members,[(e,actual[e],members[e]) for e in members if actual[e]!=members[e]]
assert len(actual)==70 and sum(map(len,actual.values()))==240
print('PASS',len(pairs),len(actual),240)
