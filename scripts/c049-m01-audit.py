"""Independent C049 activity prediction replay; no assessment rows or scoring."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np
panel,controls,pred,diag,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
SYMS=('BTCUSDT','ETHUSDT');HS=(1,6,24,168);TS=('quote','trades')
REC=('persistence','champion','seasonal_own','joint_activity','own_volatility','cross_activity','combined','seasonal_combined')
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
groups=collections.defaultdict(list)
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']=='assessment':continue
  s,p,h,o=r['symbol'],r['partition'],int(r['horizon_hours']),int(r['origin_epoch'])
  assert s in SYMS and p in ('train','development') and h in HS and o%3600==0
  assert o>=(1578441600 if p=='train' else 1704067200) and o+h*3600<(1704067200 if p=='train' else 1735689600)
  hour=int(r['hour_utc']);day=int(r['weekday_utc']);assert hour==o//3600%24 and day==(o//86400+3)%7
  x=[[float(r[f'past_{v}_{k}']) for v in ('return','rv','quote','trades')] for k in HS]
  y=[float(r['future_'+v]) for v in TS]
  groups[s,h,p].append((o,day*24+hour,x,y))
assert len(groups)==16
ctl={}
with controls.open() as f:
 for r in csv.DictReader(f):
  if r['target'] not in TS:continue
  s,h,t,o=r['symbol'],int(r['horizon_hours']),r['target'],int(r['origin_epoch'])
  champ='ridge_l10' if (s,h,t)==('ETHUSDT',6,'quote') else 'ridge_l1'
  j=0 if r['recipe']=='reference' else 1 if r['recipe']==champ else -1
  if j<0:continue
  k=(s,h,t,o,j);assert k not in ctl;ctl[k]=float(r['prediction'])
assert len(ctl)==279496
dgs=read(diag);dg={(r['symbol'],int(r['horizon_hours']),r['target'],r['recipe']):r for r in dgs}
assert len(dg)==len(dgs)==96
def unpack(rows,other):
 o=np.array([r[0] for r in rows],dtype=np.int64);bucket=np.array([r[1] for r in rows],dtype=np.int64)
 assert len(rows)==len(other) and all((a[0],a[1])==(b[0],b[1]) for a,b in zip(rows,other))
 assert (np.diff(o)>0).all()
 x=np.array([r[2] for r in rows]);cross=np.array([r[2] for r in other]);y=np.array([r[3] for r in rows])
 assert np.isfinite(x).all() and np.isfinite(cross).all() and np.isfinite(y).all()
 assert (x[:,:,1:]>=0).all() and (cross[:,:,1:]>=0).all() and (y>=0).all()
 a=math.tau*(bucket%24)/24;b=math.tau*(bucket//24)/7
 return o,bucket,x,cross,y,np.column_stack([np.sin(a),np.cos(a),np.sin(b),np.cos(b)])
def design(data,t,j):
 _,_,own,cross,_,cal=data
 parts=[np.log1p(own[:,:,t+2]),cal]
 if j in (1,4,5):parts.append(np.log1p(own[:,:,3-t]))
 if j in (2,4,5):parts.append(np.stack([own[:,:,0],np.log(np.maximum(own[:,:,1],1e-12))],axis=2).reshape(len(own),8))
 if j in (3,4,5):parts.append(np.log1p(cross[:,:,2:]).reshape(len(own),8))
 x=np.column_stack(parts);assert x.shape==(len(own),(8,12,16,16,28,28)[j])
 return x
def fit_predict(s,h,t,tr,de,j):
 x=design(tr,t,j);z=design(de,t,j);y=np.log1p(tr[4][:,t]);n=len(y)
 if j in (0,5):
  sums=np.bincount(tr[1],weights=y,minlength=168);counts=np.bincount(tr[1],minlength=168)
  season=(sums+24*y.mean())/(counts+24);y=y-season[tr[1]];offset=season[de[1]]
 else:offset=0.
 mean=x.mean(axis=0);active=np.ptp(x,axis=0)!=0;sd=np.sqrt(np.mean((x-mean)**2,axis=0));sd[~active]=1.
 x=(x-mean)/sd;z=(z-mean)/sd;x[:,~active]=0;z[:,~active]=0
 ym=y.mean();pen=.1 if (s,h,t)==('ETHUSDT',6,0) else .01
 a=x.T@x/n+pen*np.eye(x.shape[1]);b=x.T@(y-ym)/n
 l=np.linalg.cholesky(a);beta=np.linalg.solve(l.T,np.linalg.solve(l,b))
 residual=np.max(np.abs(a@beta-b));r=dg[s,h,TS[t],REC[j+2]]
 assert int(r['train_n'])==n and int(r['dev_n'])==len(de[0]) and int(r['dimension'])==x.shape[1]
 assert 0<=float(r['normal_residual'])<=1e-8*(1+np.max(np.abs(b))) and residual<=1e-8*(1+np.max(np.abs(b)))
 v=np.maximum(np.expm1(offset+ym+z@beta),0.);assert np.isfinite(v).all();return v
rows=[];total=0
with pred.open() as f:
 it=csv.DictReader(f);assert it.fieldnames==['symbol','horizon_hours','target','recipe','origin_epoch','prediction']
 for s in SYMS:
  other=SYMS[1-SYMS.index(s)]
  for k,h in enumerate(HS):
   tr=unpack(groups[s,h,'train'],groups[other,h,'train'])
   de=unpack(groups[s,h,'development'],groups[other,h,'development'])
   assert len(tr[0])==(32289,32214,31944,29880)[k] and len(de[0])==(8783,8778,8760,8616)[k]
   for t,target in enumerate(TS):
    models=[fit_predict(s,h,t,tr,de,j) for j in range(6)];errors=[0.]*8
    for i,o in enumerate(de[0]):
     expected=[ctl.pop((s,h,target,int(o),j)) for j in range(2)]+[v[i] for v in models]
     for j,(rec,ref) in enumerate(zip(REC,expected)):
      r=next(it);assert (r['symbol'],int(r['horizon_hours']),r['target'],r['recipe'],int(r['origin_epoch']))==(s,h,target,rec,int(o))
      p=float(r['prediction']);e=abs(p-ref)
      assert math.isfinite(p) and p>=0 and (p==ref if j<2 else e<=1e-5+1e-8*abs(ref)),f'prediction mismatch {s} {h} {target} {rec}'
      errors[j]=max(errors[j],e);total+=1
    rows.extend((s,h,target,rec,len(de[0]),err) for rec,err in zip(REC,errors))
 assert next(it,None) is None
assert not ctl and len(rows)==128 and total==1117984
with (out/'prediction-audit.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['symbol','horizon_hours','target','recipe','n','max_abs_discrepancy']);w.writerows(rows)
with pred.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
(out/'prediction-fingerprints.csv').write_text('artifact,sha256\npredictions,'+digest+'\n')
(out/'prediction-gate.log').write_text('PASS_ACTIVITY_REPLAY 16 128 96 1117984 zero assessment\n')
print((out/'prediction-gate.log').read_text().strip())
