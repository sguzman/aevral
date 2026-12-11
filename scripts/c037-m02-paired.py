import sys,pathlib,hashlib,zipfile,io
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def load(name,digest):
 b=(p/name).read_bytes();assert hashlib.sha256(b).hexdigest()==digest
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  for l in z.read('EVIDENCE.sha256').decode().splitlines():
   h,n=l.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
  return pd.read_csv(z.open('development-predictions.csv'),float_precision='round_trip')
d=load('c037-m02.zip','5ceeca457d235b1961895555c7c6cec107933456a8a1bcce5d0ce2b395861357')
b=load('c035-m02.zip','9c24eb93eedbc90a6a879e757bc0a5623a9fc9617fc599859396adca5b72e043')
key=['target','horizon','fold','origin'];assert len(d)==6720
w=pd.read_csv('results/C036/m03/winners.csv',float_precision='round_trip')
rows=[];leaders=[]
for (t,h,r),g in d.groupby(['target','horizon','recipe']):
 g=g.set_index(key).sort_index();control=r.replace('_w60','').replace('_w120','')
 c=b[(b.target==t)&(b.horizon==h)&(b.recipe==control)].set_index(key).sort_index()
 assert len(g)==len(c)==84 and g.index.equals(c.index) and np.array_equal(g.actual_pp,c.actual_pp)
 x=(g.prediction_pp-g.actual_pp).abs().to_numpy();y=(c.prediction_pp-c.actual_pp).abs().to_numpy();delta=x-y
 for length in sorted({6,12,24,max(6,h)}):
  rng=np.random.default_rng(20261211);ids=[];offset=0
  for f,gg in g.groupby(level='fold',sort=True):
   n=len(gg);assert n in [24,36];starts=rng.integers(0,n,size=(10000,(n+length-1)//length));ids.append(((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+offset);offset+=n
  ix=np.concatenate(ids,axis=1);lo,hi=np.quantile(delta[ix].mean(1),[.025,.975])
  rows.append([t,h,r,control,length,length==max(6,h),y.mean(),x.mean(),delta.mean(),lo,hi,int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())])
for (t,h),g in d.groupby(['target','horizon']):
 a=g.assign(ae=(g.prediction_pp-g.actual_pp).abs()).groupby('recipe').ae.mean().sort_values();prior=w[(w.target==t)&(w.horizon==h)].iloc[0]
 leaders.append([t,h,a.index[0],a.iloc[0],prior.best_family,prior.best_recipe,prior.best_mae,a.iloc[0]<prior.best_mae])
assert len(rows)==240 and len(leaders)==10
pd.DataFrame(rows,columns=['target','horizon','recipe','expanding_control','block_months','primary','control_mae','rolling_mae','delta_mae_pp','ci_low_pp','ci_high_pp','wins','ties','losses']).to_csv(out/'rolling-paired.csv',index=False,float_format='%.17g')
pd.DataFrame(leaders,columns=['target','horizon','rolling_recipe','rolling_mae','prior_family','prior_recipe','prior_mae','new_leader']).to_csv(out/'rolling-finalists.csv',index=False,float_format='%.17g')
print('PASS',len(d),len(rows),len(leaders))
