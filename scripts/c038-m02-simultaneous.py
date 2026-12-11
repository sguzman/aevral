"""C038 locked simultaneous paired bootstrap, no model fitting."""
import pathlib,sys,hashlib,zipfile,io
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='3074d74980dbdb55bf6c9a965ae2de910bbc365b06b01416835b15e9b3d945ec'
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for l in z.read('EVIDENCE.sha256').decode().splitlines():
  h,n=l.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
 D=pd.read_csv(z.open('matched-development.csv'),float_precision='round_trip')
assert len(D)==171360
D['ae']=(D.prediction_pp-D.actual_pp).abs()
lock=pd.read_csv('campaigns/038-inflation-tournament/M01-contrasts.csv')
assert len(lock)==93
rank=pd.read_csv('results/C038/m01/rankings.csv',float_precision='round_trip')
abl=pd.read_csv('results/C038/m01/matched-ablations.csv',float_precision='round_trip')
rows=[];crit=[];replay=0
for (t,h),g in D.groupby(['target','horizon'],sort=True):
 x=g.pivot(index=['fold','origin'],columns=['family','recipe'],values='ae').sort_index()
 assert x.shape==(84,204) and np.isfinite(x).all().all()
 latest=('b01','latest');mean12=('b01','mean12')
 contrasts=[('vs_latest',*r,*latest) for r in x.columns if r!=latest]+[('vs_mean12',*r,*mean12) for r in x.columns if r not in (latest,mean12)]+[tuple(r) for r in lock.itertuples(index=False,name=None)]
 assert len(contrasts)==498
 a=np.column_stack([x[nf,nr].to_numpy()-x[bf,br].to_numpy() for _,nf,nr,bf,br in contrasts])
 delta=a.mean(0)
 for i,(name,nf,nr,bf,br) in enumerate(contrasts):
  if name.startswith('vs_'):
   n=rank[(rank.target==t)&(rank.horizon==h)&(rank.family==nf)&(rank.recipe==nr)].iloc[0]
   b=rank[(rank.target==t)&(rank.horizon==h)&(rank.family==bf)&(rank.recipe==br)].iloc[0]
   ref=n.mae_pp-b.mae_pp
  else:
   r=abl[(abl.target==t)&(abl.horizon==h)&(abl.contrast==name)&(abl.new_family==nf)&(abl.new_recipe==nr)&(abl.control_family==bf)&(abl.control_recipe==br)]
   assert len(r)==1;ref=r.delta_mae_pp.iloc[0]
  assert abs(delta[i]-ref)<1e-12;replay+=1
 for length in [6,12,24]:
  rng=np.random.default_rng(20261211);ids=[];off=0
  for f,gg in x.groupby(level='fold',sort=True):
   n=len(gg);assert n in [24,36]
   starts=rng.integers(0,n,size=(10000,(n+length-1)//length))
   ids.append(((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+off);off+=n
  ix=np.concatenate(ids,axis=1);assert off==84
  # Multiplicity-preserving row counts, mathematically equivalent to resampled means.
  weights=np.zeros((10000,84),dtype=np.float64)
  np.add.at(weights,(np.arange(10000)[:,None],ix),1/84)
  draws=weights@a;sd=draws.std(axis=0,ddof=1)
  constant=np.all(a==a[0,:],axis=0)
  # Detect mathematically constant resampled means at the represented precision.
  degenerate=constant|(np.ptp(draws,axis=0)==0)|(sd==0)
  valid=~degenerate
  mx=np.max(np.abs((draws[:,valid]-delta[valid])/sd[valid]),axis=1)
  c=float(np.quantile(mx,.995,method='higher'));assert np.isfinite(c)
  lo,hi=np.quantile(draws,[.025,.975],axis=0)
  crit.append([t,h,length,length==max(6,h),c,int(valid.sum()),int(constant.sum()),int((degenerate&~constant).sum())])
  for i,r in enumerate(contrasts):
   if constant[i]:al=ah=delta[i];status='constant'
   elif degenerate[i]:al=ah=np.nan;status='unresolved'
   else:al=delta[i]-c*sd[i];ah=delta[i]+c*sd[i];status='resolved'
   rows.append([t,h,*r,length,length==max(6,h),delta[i],sd[i],lo[i],hi[i],al,ah,status,int((a[:,i]<0).sum()),int((a[:,i]==0).sum()),int((a[:,i]>0).sum())])
assert replay==4980 and len(rows)==14940 and len(crit)==30
pd.DataFrame(rows,columns=['target','horizon','contrast','new_family','new_recipe','control_family','control_recipe','block_months','primary','delta_mae_pp','bootstrap_sd','nominal_lo','nominal_hi','simultaneous_lo','simultaneous_hi','status','wins','ties','losses']).to_csv(out/'simultaneous-paired.csv',index=False,float_format='%.17g')
pd.DataFrame(crit,columns=['target','horizon','block_months','primary','critical_value','nondegenerate','constant','unresolved']).to_csv(out/'critical-values.csv',index=False,float_format='%.17g')
print('PASS',replay,len(rows),len(crit),'zero new fits')
