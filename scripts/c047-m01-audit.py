"""Independent C047 prediction replay: training only, no assessment values or losses."""
import collections,csv,hashlib,math,pathlib,sys
panel,pred,diag,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
hs=(1,6,24,168);targets=('return','rv','quote','trades');recipes=('reference','training_mean','calendar_mean','multiscale','ridge_l1','ridge_l10')
groups=collections.defaultdict(lambda:[[],[]])
with panel.open() as f:
 for r in csv.DictReader(f):
  p=r['partition']
  if p=='assessment':continue
  assert p in ('train','development')
  h=int(r['horizon_hours']);o=int(r['origin_epoch']);hour=int(r['hour_utc']);day=int(r['weekday_utc'])
  assert o+h*3600<(1704067200 if p=='train' else 1735689600)
  assert o>=(1578441600 if p=='train' else 1704067200) and 0<=hour<24 and 0<=day<7
  past=tuple(tuple(float(r[f'past_{t}_{k}']) for t in targets) for k in hs)
  future=tuple(float(r[f'future_{t}']) for t in targets)
  groups[r['symbol'],h][p=='development'].append((o,hour,day,past,future))
assert len(groups)==8
def trans(t,x):return x if t==0 else math.log(max(x,1e-12)) if t==1 else math.log1p(x)
def inv(t,x):return x if t==0 else math.exp(x) if t==1 else math.expm1(x)
def clip(t,x):
 assert math.isfinite(x)
 return x if t==0 else max(1e-12 if t==1 else 0,x)
def feat(r,t):
 _,h,d,p,_=r
 return [trans(t,a[t]) for a in p]+[math.sin(math.tau*h/24),math.cos(math.tau*h/24),math.sin(math.tau*d/7),math.cos(math.tau*d/7)]
def cholesky(a,b):
 n=len(b);l=[[0.]*n for _ in range(n)]
 for i in range(n):
  for j in range(i+1):
   v=a[i][j]-math.fsum(l[i][k]*l[j][k] for k in range(j))
   l[i][j]=math.sqrt(v) if i==j else v/l[j][j]
 y=[]
 for i in range(n):y.append((b[i]-math.fsum(l[i][j]*y[j] for j in range(i)))/l[i][i])
 x=[0.]*n
 for i in reversed(range(n)):x[i]=(y[i]-math.fsum(l[j][i]*x[j] for j in range(i+1,n)))/l[i][i]
 return x
with diag.open() as f:diags=list(csv.DictReader(f))
assert len(diags)==64
dg={(r['symbol'],int(r['horizon_hours']),r['target'],r['recipe']):r for r in diags}
assert len(dg)==64
results=[];total=0
with pred.open() as f:
 reader=csv.DictReader(f)
 assert reader.fieldnames==['symbol','horizon_hours','target','recipe','origin_epoch','prediction']
 for (sym,h),(train,dev) in sorted(groups.items()):
  assert sym in ('BTCUSDT','ETHUSDT') and h in hs
  k=hs.index(h);n=len(train)
  assert n==(32289,32214,31944,29880)[k] and len(dev)==(8783,8778,8760,8616)[k]
  for rows in (train,dev):assert all(a[0]<b[0] for a,b in zip(rows,rows[1:]))
  for t,target in enumerate(targets):
   cols=list(zip(*(feat(r,t) for r in train)))
   mean=[math.fsum(c)/n for c in cols]
   sd=[0. if min(c)==max(c) else math.sqrt(math.fsum((v-m)**2 for v in c)/n) for c,m in zip(cols,mean)]
   z=[[(v-m)/s if s else 0. for v in c] for c,m,s in zip(cols,mean,sd)]
   y=[r[4][t] for r in train];ym=math.fsum(trans(t,v) for v in y)/n;center=[trans(t,v)-ym for v in y]
   global_mean=math.fsum(y)/n
   buckets=collections.defaultdict(list)
   for r,v in zip(train,y):buckets[r[2]*24+r[1]].append(v)
   calendar=[(math.fsum(buckets[i])+24*global_mean)/(len(buckets[i])+24) for i in range(168)]
   a=[[math.fsum(u*v for u,v in zip(c,d))/n for d in z] for c in z]
   b=[math.fsum(u*v for u,v in zip(c,center))/n for c in z];coefs=[]
   for recipe,pen in [('ridge_l1',.01),('ridge_l10',.1)]:
    mat=[[v+(pen if i==j else 0.) for j,v in enumerate(row)] for i,row in enumerate(a)]
    coef=cholesky(mat,b)
    residual=max(abs(math.fsum(u*v for u,v in zip(row,coef))-rhs) for row,rhs in zip(mat,b))
    d=dg[sym,h,target,recipe]
    assert int(d['train_n'])==n and int(d['dev_n'])==len(dev)
    assert math.isfinite(float(d['normal_residual'])) and 0<=float(d['normal_residual'])<=1e-8*(1+max(map(abs,b)))
    assert residual<=1e-8*(1+max(map(abs,b)));coefs.append(coef)
   errors=[0.]*6
   for r in dev:
    o,hour,day,p,_=r
    zz=[(v-m)/s if s else 0. for v,m,s in zip(feat(r,t),mean,sd)]
    values=[0. if t==0 else p[k][t],global_mean,calendar[day*24+hour],math.fsum(w*a[t]*h/j for w,a,j in zip((.5,.25,.15,.10),p,hs))]+[inv(t,ym+math.fsum(a*b for a,b in zip(zz,c))) for c in coefs]
    for i,(recipe,ref) in enumerate(zip(recipes,values)):
     row=next(reader);assert (row['symbol'],int(row['horizon_hours']),row['target'],row['recipe'],int(row['origin_epoch']))==(sym,h,target,recipe,o)
     ref=clip(t,ref);actual=float(row['prediction']);assert math.isfinite(actual) and (t==0 or actual>= (1e-12 if t==1 else 0))
     err=abs(actual-ref);tol=(1e-10 if t<2 else 1e-5)+1e-8*abs(ref)
     assert err<=tol,f'prediction tolerance failed {sym} {h} {target} {recipe}'
     errors[i]=max(errors[i],err);total+=1
   results.extend((sym,h,target,rec,len(dev),err) for rec,err in zip(recipes,errors))
 assert next(reader,None) is None
assert total==1676976 and len(results)==192
with (out/'prediction-audit.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['symbol','horizon_hours','target','recipe','n','max_abs_discrepancy']);w.writerows(results)
with pred.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
(out/'fingerprints.csv').write_text('artifact,sha256\npredictions,'+digest+'\n')
(out/'gate.log').write_text(f'PASS_REPLAY 32 192 64 {total} zero assessment\n')
