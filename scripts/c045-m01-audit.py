import csv,sys,pathlib,collections,math
from statistics import fmean
p,lock,out=map(pathlib.Path,sys.argv[1:4])
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def idx(rows,fields):
 d={tuple(r[k] for k in fields):r for r in rows};assert len(d)==len(rows);return d
def close(a,b,tol=1e-10):
 assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol*max(1,abs(a),abs(b)),(a,b)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def proj(v):
 s=sorted(v,reverse=True);rho=max(i for i in range(1,len(s)+1) if s[i-1]>(math.fsum(s[:i])-1)/i)
 theta=(math.fsum(s[:rho])-1)/rho;return [max(x-theta,0) for x in v]
err=idx(read(p),['target','horizon','family','recipe','fold','origin'])
pools=collections.defaultdict(lambda:collections.defaultdict(list))
for r in read(lock/'pools.csv'):
 g=r['target'],r['horizon'],r['pool'];pools[g][r['component_family']].append((r['recipe'],int(r['within_family_den'])));assert r['within_family_num']=='1'
keys=collections.defaultdict(list)
for r in read(lock/'fit-keys.csv'):keys[r['target'],r['horizon'],r['fit_id'],r['role']].append(r)
schedule=idx(read(lock/'schedule.csv'),['target','horizon','fit_id'])
fit=idx(read(out/'fits.csv'),['target','horizon','pool','fit_id','lambda'])
weights=collections.defaultdict(dict)
for r in read(out/'weights.csv'):
 g=tuple(r[k] for k in ('target','horizon','pool','fit_id','lambda'));assert r['family'] not in weights[g];weights[g][r['family']]=float(r['weight'])
selected=idx(read(out/'selected.csv'),['target','horizon','pool'])
assert len(pools)==len(selected)==40 and set(fit)==set(weights)
seen=set();passed=finals=0
ladder=['0.01','0.1','1','10','100']
for g,components in sorted(pools.items()):
 t=g[:2];names=sorted(components);k=len(names);u=1/k
 for recipes in components.values():assert all(d==len(recipes) for _,d in recipes)
 def matrix(id,role):
  sc=schedule[*t,id];rs=keys.get((*t,id,role),[])
  assert len(rs)==int(sc['train_n' if role=='train' else 'validation_n'])
  assert len({(r['fold'],r['origin']) for r in rs})==len(rs)
  result=[]
  for r in rs:
   if role=='train':assert r['available_date']<sc['cutoff'] and r['origin']+'-01'<sc['cutoff']
   else:assert r['fold']==id and r['origin']+'-01'>=sc['cutoff']
   row=[]
   for f in names:
    z=[err[*t,f,recipe,r['fold'],r['origin']] for recipe,_ in components[f]]
    assert all(x['available_date']==r['available_date'] for x in z)
    row.append(fmean(float(x['error_pp']) for x in z))
   result.append(row)
  return result
 def verify(id,l):
  global passed
  key=(*g,id,l);r=fit[key];seen.add(key);e=matrix(id,'train');v=matrix(id,'validation');n=len(e);lam=float(l)
  assert int(r['train_n'])==n and int(r['validation_n'])==len(v) and 0<=int(r['iterations'])<=100000
  assert set(weights[key])==set(names);w=[weights[key][f] for f in names]
  assert all(x>=0 and math.isfinite(x) for x in w);close(math.fsum(w),1,1e-12)
  scale=max(fmean(fmean(x)**2 for x in e),1e-12);pred=[dot(x,w) for x in e]
  obj=fmean(x*x for x in pred)/scale+lam*k*math.fsum((x-u)**2 for x in w)
  grad=[2*(fmean(x[i]*y for x,y in zip(e,pred))/scale+lam*k*(w[i]-u)) for i in range(k)]
  L=2*(fmean(math.fsum(y*y for y in x) for x in e)/scale+lam*k)
  res=max(abs(x-y) for x,y in zip(w,proj([x-y/L for x,y in zip(w,grad)])))
  mu=fmean(y for x,y in zip(w,grad) if x>1e-12);cert=max(abs(y-mu) if x>1e-12 else max(mu-y,0) for x,y in zip(w,grad))
  loss=math.fsum(abs(dot(x,w)) for x in v)
  for col,val in [('scale',scale),('objective',obj),('residual',res),('kkt',cert),('validation_sum_abs',loss)]:close(float(r[col]),val,1e-10)
  ok=r['status']=='passed';assert r['status'] in ('passed','failed')
  if ok:assert res<=1.0001e-10 and cert<=1.0001e-7;passed+=1
  return ok,loss,len(v)
 sums={l:0. for l in ladder};vn=0;ok=True
 for id in ('D2','D3'):
  if schedule[*t,id]['status']!='eligible':continue
  for l in ladder:
   good,loss,n=verify(id,l);ok &= good;sums[l]+=loss
  vn+=n
 r=selected[g];assert int(r['validation_n'])==vn
 if not ok:assert r['status']=='inner_failed';continue
 best=min(sums.values())/vn;l=next(l for l in reversed(ladder) if sums[l]/vn<=best+1e-12)
 assert r['lambda']==l;close(float(r['validation_mae']),sums[l]/vn)
 good,_,_=verify('FINAL',l);assert r['status']==('passed' if good else 'final_failed');finals+=good
assert seen==set(fit) and len(fit)<=360
print('PASS',len(fit),passed,finals)
