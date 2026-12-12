"""C048 independent prediction replay, no assessment scoring."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np
features,cal,panel,controls,pred,diag,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
SYMS=('BTCUSDT','ETHUSDT');HS=(1,6,24,168);REC=('persistence','champion','ewma_short','ewma_long','garch_fast','garch_persistent','ridge_own','ridge_cross','ridge_combined')
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
feat={}
for r in read(features):
 s,p,o=r['symbol'],r['partition'],int(r['origin_epoch']);k=(s,p,o)
 assert s in SYMS and p in ('train','development') and k not in feat
 v=np.array([[float(r[f'past_{t}_{h}']) for t in ('return','rv','negative_rv','jump')] for h in HS])
 st=None if p=='train' else tuple(float(r[x]) for x in REC[2:6])
 assert np.isfinite(v).all() and (v[:,1:]>=0).all()
 feat[k]=(v,st)
assert len(feat)==82144
c={r['symbol']:float(r['mean_sq_return']) for r in read(cal)}
assert set(c)==set(SYMS) and all(math.isfinite(v) and v>0 for v in c.values())
groups=collections.defaultdict(list)
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']=='assessment':continue
  s,p,h,o=r['symbol'],r['partition'],int(r['horizon_hours']),int(r['origin_epoch'])
  assert p in ('train','development') and h in HS and s in SYMS
  assert o>= (1578441600 if p=='train' else 1704067200) and o+h*3600<(1704067200 if p=='train' else 1735689600)
  groups[s,h,p].append((o,float(r['future_rv'])))
assert len(groups)==16
ctl={}
with controls.open() as f:
 for r in csv.DictReader(f):
  if r['target']!='rv':continue
  s,h,o=r['symbol'],int(r['horizon_hours']),int(r['origin_epoch'])
  j=0 if r['recipe']=='reference' else 1 if r['recipe']==('multiscale' if h==1 else 'ridge_l10') else -1
  if j<0:continue
  k=(s,h,o,j);assert k not in ctl;ctl[k]=float(r['prediction'])
assert len(ctl)==139748
dgs=read(diag);dg={(r['symbol'],int(r['horizon_hours']),r['recipe']):r for r in dgs};assert len(dg)==len(dgs)==24
def lr(v):return np.log(np.maximum(v,1e-12))
def matrix(s,p,rows,j):
 other=SYMS[1-SYMS.index(s)]
 origins=np.array([o for o,y in rows],dtype=np.int64)
 own=np.array([feat[s,p,int(o)][0] for o in origins]);cross=np.array([feat[other,p,int(o)][0] for o in origins])
 a=math.tau*(origins//3600%24)/24;b=math.tau*((origins//86400+3)%7)/7
 parts=[lr(own[:,:,1]),np.column_stack([np.sin(a),np.cos(a),np.sin(b),np.cos(b)])]
 if j!=1:parts.append(np.stack([own[:,:,0],lr(own[:,:,2]),lr(own[:,:,3])],axis=2).reshape(len(rows),12))
 if j!=0:parts.append(lr(cross[:,:,1]))
 x=np.column_stack(parts);assert x.shape==(len(rows),(20,12,24)[j]) and np.isfinite(x).all();return x
def ridge(s,h,tr,de,j):
 x=matrix(s,'train',tr,j);z=matrix(s,'development',de,j);y=lr(np.array([v for _,v in tr]));n=len(tr)
 m=x.mean(axis=0);sd=np.sqrt(np.mean((x-m)**2,axis=0));sd[np.ptp(x,axis=0)==0]=1
 active=np.ptp(x,axis=0)!=0;x=(x-m)/sd;z=(z-m)/sd;x[:,~active]=0;z[:,~active]=0
 ym=y.mean();a=x.T@x/n+.1*np.eye(x.shape[1]);b=x.T@(y-ym)/n
 l=np.linalg.cholesky(a);beta=np.linalg.solve(l.T,np.linalg.solve(l,b));res=np.max(np.abs(a@beta-b))
 r=dg[s,h,REC[6+j]]
 assert int(r['train_n'])==n and int(r['dev_n'])==len(de) and int(r['dimension'])==x.shape[1]
 assert 0<=float(r['normal_residual'])<=1e-8*(1+np.max(np.abs(b))) and res<=1e-8*(1+np.max(np.abs(b)))
 return np.maximum(np.exp(ym+z@beta),1e-12)
def garch(v,m,p,n):
 acc=0.
 for _ in range(n):acc+=v;v=(1-p)*m+p*v
 return max(acc,1e-12)
rows=[];total=0
with pred.open() as f:
 it=csv.DictReader(f);assert it.fieldnames==['symbol','horizon_hours','recipe','origin_epoch','prediction']
 for s in SYMS:
  for k,h in enumerate(HS):
   tr=groups[s,h,'train'];de=groups[s,h,'development'];assert len(tr)==(32289,32214,31944,29880)[k] and len(de)==(8783,8778,8760,8616)[k]
   for part in (tr,de):assert all(a[0]<b[0] for a,b in zip(part,part[1:]))
   models=[ridge(s,h,tr,de,j) for j in range(3)];errors=[0.]*9
   for i,(o,_) in enumerate(de):
    v=feat[s,'development',o][1];m=c[s];n=h*12
    expected=[ctl.pop((s,h,o,0)),ctl.pop((s,h,o,1)),max(v[0]*n,1e-12),max(v[1]*n,1e-12),garch(v[2],m,.10+.85,n),garch(v[3],m,.05+.94,n),*(p[i] for p in models)]
    for j,(rec,ref) in enumerate(zip(REC,expected)):
     r=next(it);assert (r['symbol'],int(r['horizon_hours']),r['recipe'],int(r['origin_epoch']))==(s,h,rec,o)
     p=float(r['prediction']);err=abs(p-ref);assert math.isfinite(p) and p>=1e-12
     assert (p==ref if j<2 else err<=1e-10+1e-8*abs(ref)),f'prediction mismatch {s} {h} {rec}'
     errors[j]=max(errors[j],err);total+=1
   rows.extend((s,h,rec,len(de),err) for rec,err in zip(REC,errors))
 assert next(it,None) is None
assert not ctl and total==628866 and len(rows)==72
with (out/'prediction-audit.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['symbol','horizon_hours','recipe','n','max_abs_discrepancy']);w.writerows(rows)
with pred.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
(out/'prediction-fingerprints.csv').write_text('artifact,sha256\npredictions,'+h+'\n')
(out/'prediction-gate.log').write_text('PASS_VOL_REPLAY 8 72 24 628866 zero assessment\n')
print((out/'prediction-gate.log').read_text().strip())
