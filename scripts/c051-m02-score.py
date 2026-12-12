"""C051 M02 development-only realized covariance scores and simultaneous intervals."""
import csv,hashlib,math,pathlib,sys
import numpy as np

targets,pred,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784;START=1704067200;B=10000
HS=(1,6,24,168)
RS=("static_cov","persistence_cov","multiscale_cov","static_corr_strong","persistence_corr_strong","multiscale_corr_strong","shrink_corr_strong","factor_multiscale","ridge_corr_strong","ridge_lag_corr_strong")
contrasts=[(h,r) for h in HS for j,r in enumerate(RS) if j!=3]
C=len(contrasts);assert C==36 and np.__version__=="2.3.5"
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
actual={h:np.full((N-h,3),np.nan) for h in HS}
with targets.open(newline='') as f:
 reader=csv.reader(f);assert next(reader)==["partition","horizon_hours","origin_epoch","future_a","future_b","future_c"]
 for row in reader:
  assert len(row)==6
  if row[0]=="train":continue
  assert row[0]=="development"
  h,o=int(row[1]),int(row[2]);i=(o-START)//3600
  assert h in HS and (o-START)%3600==0 and 0<=i<N-h and np.isnan(actual[h][i]).all()
  actual[h][i]=[float(v) for v in row[3:]]
for h,y in actual.items():
 assert np.isfinite(y).all()
 a,b,c=y.T;assert (a>=0).all() and (b>=0).all()
 d=np.sqrt(a*b);assert (np.abs(c)<=d+1e-10+1e-8*d).all()
metrics=[];attribution=[]
delta=np.zeros((N,C));mask=np.zeros((N,C));base=[];counts=[];signs=[]
def err(v):
 return (float(np.abs(v).mean()),float(np.sqrt(np.square(v).mean())),float(v.mean()))
with pred.open(newline='') as f:
 reader=csv.reader(f);assert next(reader)==["horizon_hours","origin_epoch","recipe","a","b","c"]
 for h in HS:
  n=N-h;y=actual[h];p=np.empty((n,10,3))
  for i in range(n):
   for j,r in enumerate(RS):
    row=next(reader);assert len(row)==6 and row[:3]==[str(h),str(START+3600*i),r]
    p[i,j]=[float(v) for v in row[3:]]
  assert np.isfinite(p).all()
  A,Bb,Cc=np.moveaxis(p,-1,0);a,b,c=y.T
  det=A*Bb-Cc*Cc;assert (A>0).all() and (Bb>0).all() and (det>0).all()
  for j in (4,5,6,8,9):assert np.array_equal(p[:,j,:2],p[:,3,:2])
  loss=np.log(det)+(Bb*a[:,None]+A*b[:,None]-2*Cc*c[:,None])/det
  assert np.isfinite(loss).all()
  valid=(a>0)&(b>0);nc=int(valid.sum())
  rc=np.clip(c[valid]/np.sqrt(a[valid]*b[valid]),-1,1)
  for j,r in enumerate(RS):
   ce=err(Cc[:,j]-c)
   re=err(Cc[valid,j]/np.sqrt(A[valid,j]*Bb[valid,j])-rc) if nc else ('','','')
   ea=err(A[:,j]-a);eb=err(Bb[:,j]-b)
   metrics.append((h,r,n,float(loss[:,j].mean()),*ce,nc,n-nc,*re,float((np.log(A[:,j])+a/A[:,j]).mean()),*ea[:2],float((np.log(Bb[:,j])+b/Bb[:,j]).mean()),*eb[:2]))
  for j,k in ((4,3),(5,3),(6,3),(8,3),(9,3),(9,8)):
   attribution.append((h,RS[j],RS[k],n,float((loss[:,j]-loss[:,k]).mean())))
  for j,r in enumerate(RS):
   if j==3:continue
   i=len(base);assert contrasts[i]==(h,r)
   d=loss[:,j]-loss[:,3];delta[:n,i]=d;mask[:n,i]=1
   base.append(float(d.mean()));counts.append(n);signs.append((int((d<0).sum()),int((d==0).sum()),int((d>0).sum())))
 assert next(reader,None) is None
base=np.array(base);counts=np.array(counts)
constant=np.array([np.all(delta[:n,i]==delta[0,i]) for i,n in enumerate(counts)])
dp=np.vstack([np.zeros((1,C)),np.cumsum(np.concatenate([delta,delta]),axis=0)])
mp=np.vstack([np.zeros((1,C)),np.cumsum(np.concatenate([mask,mask]),axis=0)])
rows=[];critical=[];uppers={}
for L in (168,336,672):
 k=math.ceil(N/L);lengths=[L]*(k-1)+[N-(k-1)*L]
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(B,k),dtype=np.int64)
 digest=hashlib.sha256(starts.astype('<i8').tobytes(order='C')).hexdigest()
 boot=np.empty((B,C))
 for a in range(0,B,128):
  z=starts[a:a+128];num=np.zeros((len(z),C));den=np.zeros_like(num)
  for j,l in enumerate(lengths):
   i=z[:,j];num+=dp[i+l]-dp[i];den+=mp[i+l]-mp[i]
  b=boot[a:a+len(z)];b.fill(np.nan);np.divide(num,den,out=b,where=den>0)
 valid=np.isfinite(boot).sum(axis=0);assert (valid>=9500).all()
 boot[:,constant]=base[constant]
 sd=np.nanstd(boot,axis=0,ddof=1);sd[constant]=0
 non=~constant;assert (sd[non]>0).all()
 joint=np.isfinite(boot[:,non]).all(axis=1);assert joint.sum()>=9500
 cv=float(np.quantile(np.max(np.abs((boot[joint][:,non]-base[non])/sd[non]),axis=1),.95,method='higher')) if non.any() else 0.
 critical.append((L,int(joint.sum()),int(non.sum()),int(constant.sum()),cv,digest))
 for i,key in enumerate(contrasts):
  lo,hi=base[i]-cv*sd[i],base[i]+cv*sd[i]
  nom=np.nanquantile(boot[:,i],[.025,.975])
  rows.append((*key,L,L==336,int(counts[i]),int(valid[i]),float(base[i]),float(sd[i]),float(nom[0]),float(nom[1]),float(lo),float(hi),'constant' if constant[i] else 'resolved',*signs[i]))
  uppers.setdefault(key,[]).append(float(hi))
classification=[(*key,float(base[i]),'robust' if base[i]<0 and max(uppers[key])<0 else 'suggestive' if base[i]<0 else 'no_observed_improvement') for i,key in enumerate(contrasts)]
write('metrics.csv',['horizon_hours','recipe','n','mean_matrix_loss','covariance_mae','covariance_rmse','covariance_bias','correlation_n','correlation_excluded','correlation_mae','correlation_rmse','correlation_bias','btc_qlike','btc_mae','btc_rmse','eth_qlike','eth_mae','eth_rmse'],metrics)
write('attribution.csv',['horizon_hours','candidate','reference','n','mean_matrix_loss_delta'],attribution)
write('intervals.csv',['horizon_hours','recipe','block_hours','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','adjusted_lo','adjusted_hi','status','wins','ties','losses'],rows)
write('critical.csv',['block_hours','joint_valid_draws','nonconstant','constant','critical_value','starts_sha256'],critical)
write('classification.csv',['horizon_hours','recipe','delta','classification'],classification)
assert (len(metrics),len(attribution),len(rows),len(classification))==(40,24,108,36)
gate='PASS_COV_SCORE 40 24 36 108 30000 zero assessment'
(out/'gate.log').write_text(gate+'\n');print(gate)
