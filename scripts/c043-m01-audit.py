import csv,sys,pathlib,math,collections
from statistics import fmean
p,pool,reg,out=map(pathlib.Path,sys.argv[1:5])
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def idx(rows,keys):
 d={tuple(r[k] for k in keys):r for r in rows};assert len(d)==len(rows);return d
def ck(x,y):assert math.isclose(float(x),y,rel_tol=1e-12,abs_tol=1e-12),(x,y)
errors=idx(read(p),['target','horizon','family','recipe','fold','origin'])
pools=collections.defaultdict(lambda:collections.defaultdict(list))
for r in read(pool):pools[r['target'],r['horizon'],r['pool']][r['component_family']].append(r)
dev=collections.defaultdict(list)
for r in read(reg):
 if r['partition']=='development':
  assert r['target_available_et_date']<'2021-01-01';dev[r['target'],r['horizon']].append(r)
assert sum(map(len,dev.values()))==838
fields=['target','horizon','pool','scheme','regime']
vectors=idx(read(out/'vectors.csv'),fields);ws=idx(read(out/'weights.csv'),fields+['family'])
seen=set();seenw=set();counts=collections.Counter()
for g,m in pools.items():
 rows=dev[g[:2]];families=sorted(m)
 def risks(rs):
  q=[]
  for f in families:
   recipes=m[f];assert all(int(x['within_family_den'])==len(recipes) and x['within_family_num']=='1' for x in recipes)
   es=[]
   for r in rs:
    z=[errors[*g[:2],f,x['recipe'],r['fold'],r['origin']] for x in recipes]
    assert all(x['available_date']==r['target_available_et_date'] for x in z)
    es.append(fmean(float(x['error_pp']) for x in z))
   q.append(fmean(x*x for x in es))
  return q
 q=risks(rows);s=max(fmean(q),1e-12)
 def norm(q):
  z=[1/(x/s+.1) for x in q];return [x/math.fsum(z) for x in z]
 glob=norm(q)
 for scheme,regs in [('global',['all']),('level',['negative','low','high','missing']),('volatility',['low','high','missing'])]:
  for r in regs:
   key=(*g,scheme,r);seen.add(key);sub=[x for x in rows if scheme=='global' or x[scheme]==r];n=len(sub);qr=risks(sub) if n else None
   if scheme=='global':v=glob;status='global'
   elif r=='missing' or n<12:v=glob;status='fallback'
   elif n==len(rows):v=glob;status='global_equivalent'
   else:v=[(n*x+24*y)/(n+24) for x,y in zip(norm(qr),glob)];status='local'
   counts[status]+=1;z=vectors[key];assert int(z['n'])==n and int(z['global_n'])==len(rows) and z['status']==status;ck(z['scale'],s)
   actual=[]
   for i,f in enumerate(families):
    k=(*key,f);seenw.add(k);z=ws[k];ck(z['global_mse'],q[i]);ck(z['weight'],v[i]);actual.append(float(z['weight']))
    if qr is None:assert z['local_mse']==''
    else:ck(z['local_mse'],qr[i])
   assert all(x>0 for x in actual);ck(math.fsum(actual),1.)
assert seen==set(vectors) and seenw==set(ws)
assert counts=={'global':20,'local':70,'fallback':60,'global_equivalent':10}
print('PASS',len(seen),counts['local'],counts['fallback'],counts['global_equivalent'])
