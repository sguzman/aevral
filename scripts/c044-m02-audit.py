"""Independent NumPy replay of C044 fits, source maturity and prediction keys."""
import csv,sys,pathlib,hashlib,collections
import numpy as np
h,t,p=map(pathlib.Path,sys.argv[1:4])
assert hashlib.sha256(t.read_bytes()).hexdigest()=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def idx(rows,keys):
 d={tuple(r[k] for k in keys):r for r in rows};assert len(d)==len(rows);return d
def mi(s):return int(s[:4])*12+int(s[5:7])-1
H=read(h);assert len(H)==3118
L={}
for r in read(t):
 if r['status']=='matched' and r['conservative_available_et_date']<'2021-01-01':
  k=r['target'],mi(r['reference_month']);assert k not in L
  L[k]=(r['conservative_available_et_date'],float(r['index_derived_mom_pp']))
def haar(x):
 z=np.asarray(x,dtype=float);d=[]
 while len(z)>1:
  d.append((z[0]-z[1])/2);z=(z[::2]+z[1::2])/2
 return np.array([z[0],*d[::-1]])
raw=[f'lag{i}' for i in range(2,18)];cn=['a16','d8','d4','d2','d1'];sets={'raw16':raw,'raw5':['lag2','lag3','lag5','lag9','lag17'],'haar5':cn}
recipes=['raw16_l1','raw16_l10','raw5_l1','raw5_l10','haar5_l1','haar5_l10','component_l1','component_l10','component_mixed']
g=['target','horizon','fold'];fkey=g+['feature_set','component','lambda']
T=idx(read(p/'training.csv'),g+['origin_et_month']);P=idx(read(p/'preprocessing.csv'),g+['feature_set','feature']);F=idx(read(p/'fits.csv'),fkey);W=idx(read(p/'weights.csv'),fkey+['feature']);O=idx(read(p/'predictions.csv'),g+['origin_et_month','recipe']);C=idx(read(p/'component-predictions.csv'),g+['origin_et_month','lambda','component']);M=idx(read(p/'missing.csv'),g+['origin_et_month','recipe'])
counts=collections.Counter();errors=collections.defaultdict(float)
def check(k,a,b,tol=1e-10):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
 e=float(np.max(np.abs(a-b))) if a.size else 0.;assert e<=tol,(k,e);errors[k]=max(errors[k],e)
def features(r):
 x=np.array([float(r[k]) for k in raw]);c=haar(x);check('haar',c,[float(r[k]) for k in cn]);check('reconstruction',c.sum(),x[0]);return dict(zip(raw+cn,np.r_[x,c]))
for task in sorted({(r['target'],r['horizon']) for r in H}):
 rows=[r for r in H if (r['target'],r['horizon'])==task]
 for fold,cut in [('D1','2012-01-01'),('D2','2015-01-01'),('D3','2017-01-01'),('assessment','2021-01-01')]:
  gk=(*task,fold)
  train=[r for r in rows if r['partition']!='assessment' and r['origin_et_month']+'-01'<cut and r['target_available_et_date']<cut and r['history_complete']=='1' and r['component_label_complete']=='1']
  test=[r for r in rows if (r['partition']=='assessment' if fold=='assessment' else r['partition']=='development' and r['fold']==fold)]
  good=[r for r in test if r['history_complete']=='1']
  X=[features(r) for r in train];Xt=[features(r) for r in good];Y=[]
  for r in train:
   v=[L[r['target'],mi(r['reference_month'])-j] for j in range(16)]
   assert v[0][0]==r['target_available_et_date'] and all(d<=v[0][0]<cut for d,_ in v)
   y=np.r_[v[0][1],haar([x for _,x in v])];check('label_sum',y[0],y[1:].sum())
   z=T.pop((*gk,r['origin_et_month']));assert z['cutoff']==cut;check('training',y,[float(z[k]) for k in ['actual_pp']+cn]);Y.append(y);counts['training']+=1
  Y=np.array(Y);pred={};cp={}
  for name,cols in sets.items():
   kept=[];seen=set()
   for col in sorted(cols):
    x=np.array([r[col] for r in X]);mu=x.mean();sd=x.std();k=tuple(0. if v==0 else v for v in x)
    decision='constant' if sd<=1e-12 else 'duplicate' if k in seen else 'kept'
    z=P.pop((*gk,name,col));assert z['decision']==decision and int(z['n'])==len(train)
    if decision=='kept':
     seen.add(k);kept.append((col,mu,sd));check('mean',mu,float(z['mean']));check('scale',sd,float(z['scale']))
    else:assert z['mean']==z['scale']==''
    counts['preprocessing']+=1
   A=np.array([[(r[k]-m)/s for k,m,s in kept] for r in X]);B=np.array([[(r[k]-m)/s for k,m,s in kept] for r in Xt])
   for ci,component in enumerate(['actual']+cn if name=='haar5' else ['actual']):
    y=Y[:,ci];inter=y.mean()
    for lam in (1,10):
     fk=(*gk,name,component,str(lam));z=F.pop(fk);assert int(z['n'])==len(train)
     w=np.linalg.solve(A.T@A+len(train)*lam*np.eye(A.shape[1]),A.T@(y-inter))
     check('intercept',inter,float(z['intercept']))
     stored=np.array([float(W.pop((*fk,k))['weight']) for k,_,_ in kept]);check('weight',w,stored);counts['weights']+=len(w)
     grad=A.T@(A@stored+float(z['intercept'])-y)/len(y)+lam*stored
     assert np.max(np.abs(grad))<1e-8 and float(z['kkt'])<1e-8
     check('kkt',np.max(np.abs(grad)),float(z['kkt']))
     v=B@w+inter;counts['fits']+=1
     if ci==0:pred[f'{name}_l{lam}']=v
     else:
      cp[lam,component]=v
      for r,val in zip(good,v):
       z=C.pop((*gk,r['origin_et_month'],str(lam),component));check('component',val,float(z['prediction_pp']));counts['components']+=1
  for lam in (1,10):
   pred[f'component_l{lam}']=sum(cp[lam,c] for c in cn);check('linearity',pred[f'component_l{lam}'],pred[f'haar5_l{lam}'])
  pred['component_mixed']=sum(cp[10 if i<2 else 1,c] for i,c in enumerate(cn))
  assert set(pred)==set(recipes)
  for recipe,v in pred.items():
   for r,val in zip(good,v):
    z=O.pop((*gk,r['origin_et_month'],recipe));check('prediction',val,float(z['prediction_pp']));counts['predictions']+=1
  for r in test:
   if r['history_complete']=='1':continue
   for recipe in recipes:
    assert M.pop((*gk,r['origin_et_month'],recipe))['reason']=='incomplete_history';counts['missing']+=1
assert not any((T,P,F,W,O,C,M))
assert [counts[k] for k in ['fits','predictions','missing','components','training','preprocessing']]==[640,12474,468,13860,7392,1040]
print(dict(counts));print(dict(errors));print('PASS')
