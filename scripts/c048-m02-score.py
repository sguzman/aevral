"""C048 M02: frozen development-only metrics and simultaneous circular-block intervals."""
import csv,hashlib,math,pathlib,sys
import numpy as np
panel,pred,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
N=8784; B=10000; START=1704067200
SYMS=('BTCUSDT','ETHUSDT');HS=(1,6,24,168);TS=('rv',)
RS=('persistence','champion','ewma_short','ewma_long','garch_fast','garch_persistent','ridge_own','ridge_cross','ridge_combined')
tasks=[(s,h,t) for s in SYMS for h in HS for t in TS]
contrasts=[(*k,r) for k in tasks for r in RS[2:]]
assert len(tasks)==8 and len(contrasts)==56
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
actual={(s,h):np.full((N,1),np.nan) for s in SYMS for h in HS}
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']!='development':continue
  s,h=r['symbol'],int(r['horizon_hours']);o=int(r['origin_epoch']);i=(o-START)//3600
  assert (o-START)%3600==0 and 0<=i<N-h and np.isnan(actual[s,h][i]).all()
  actual[s,h][i]=[float(r['future_'+t]) for t in TS]
for (s,h),a in actual.items():assert np.isfinite(a[:N-h]).all() and np.isnan(a[N-h:]).all()
forecasts={k:np.full((N,9),np.nan) for k in tasks}
with pred.open() as f:
 for r in csv.DictReader(f):
  s,h,t,rec=r['symbol'],int(r['horizon_hours']),'rv',r['recipe'];o=int(r['origin_epoch']);i=(o-START)//3600;j=RS.index(rec)
  assert (o-START)%3600==0 and 0<=i<N-h and np.isnan(forecasts[s,h,t][i,j])
  forecasts[s,h,t][i,j]=float(r['prediction'])
assert sum(np.isfinite(a).sum() for a in forecasts.values())==628866
metrics=[];delta=np.zeros((N,56));mask=np.zeros((N,56));base=[];counts=[];signs=[]
for s,h,t in tasks:
 n=N-h;y=actual[s,h][:n,TS.index(t),None];p=forecasts[s,h,t][:n];assert np.isfinite(p).all()
 if t=='return':loss=(p-y)**2
 elif t=='rv':
  assert (p>=1e-12).all() and (y>=0).all();loss=np.log(p)+y/p
 else:
  assert (p>=0).all() and (y>=0).all();loss=(np.log1p(p)-np.log1p(y))**2
 assert np.isfinite(loss).all()
 e=p-y
 for j,r in enumerate(RS):
  metrics.append((s,h,t,r,n,float(loss[:,j].mean()),float(np.abs(e[:,j]).mean()),float(np.sqrt(np.mean(e[:,j]**2))),float(e[:,j].mean()),float(np.abs(np.sqrt(p[:,j])-np.sqrt(y[:,0])).mean()),float(np.sqrt(np.mean((np.sqrt(p[:,j])-np.sqrt(y[:,0]))**2))),float(np.mean(np.sqrt(p[:,j])-np.sqrt(y[:,0])))))
 for j,r in enumerate(RS[2:],2):
  i=len(base);d=loss[:,j]-loss[:,1];delta[:n,i]=d;mask[:n,i]=1
  base.append(float(np.mean(d)));counts.append(n);signs.append((int(np.sum(d<0)),int(np.sum(d==0)),int(np.sum(d>0))))
base=np.array(base);counts=np.array(counts);constant=np.array([np.all(delta[:n,i]==delta[0,i]) for i,n in enumerate(counts)])
# doubled prefix lattice permits circular contiguous block sums without hourly index expansion
dp=np.vstack([np.zeros((1,56)),np.cumsum(np.concatenate([delta,delta]),axis=0)])
mp=np.vstack([np.zeros((1,56)),np.cumsum(np.concatenate([mask,mask]),axis=0)])
rows=[];critical=[];uppers={}
for L in (168,336,672):
 k=math.ceil(N/L);lengths=[L]*(k-1)+[N-(k-1)*L]
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(B,k),dtype=np.int64)
 digest=hashlib.sha256(starts.astype('<i8').tobytes(order='C')).hexdigest()
 boot=np.empty((B,56))
 for a in range(0,B,128):
  z=starts[a:a+128];num=np.zeros((len(z),56));den=np.zeros_like(num)
  for j,l in enumerate(lengths):
   i=z[:,j];num+=dp[i+l]-dp[i];den+=mp[i+l]-mp[i]
  np.divide(num,den,out=boot[a:a+len(z)],where=den>0);boot[a:a+len(z)][den==0]=np.nan
 valid=np.isfinite(boot).sum(axis=0);assert (valid>=9500).all()
 boot[:,constant]=base[constant]
 sd=np.nanstd(boot,axis=0,ddof=1);sd[constant]=0
 non=~constant;assert (sd[non]>0).all()
 joint=np.isfinite(boot[:,non]).all(axis=1);assert joint.sum()>=9500
 cv=float(np.quantile(np.max(np.abs((boot[joint][:,non]-base[non])/sd[non]),axis=1),.95,method='higher'))
 critical.append((L,int(joint.sum()),int(non.sum()),int(constant.sum()),cv,digest))
 for i,key in enumerate(contrasts):
  lo,hi=base[i]-cv*sd[i],base[i]+cv*sd[i]
  nom=np.nanquantile(boot[:,i],[.025,.975]);status='constant' if constant[i] else 'resolved'
  rows.append((*key,L,L==336,int(counts[i]),int(valid[i]),float(base[i]),float(sd[i]),float(nom[0]),float(nom[1]),float(lo),float(hi),status,*signs[i]))
  uppers.setdefault(key,[]).append(float(hi))
classification=[(*key,float(base[i]),'robust' if base[i]<0 and max(uppers[key])<0 else 'suggestive' if base[i]<0 else 'no_observed_improvement') for i,key in enumerate(contrasts)]
write('metrics.csv',['symbol','horizon_hours','target','recipe','n','mean_loss','mae','rmse','bias','vol_mae','vol_rmse','vol_bias'],metrics)
write('intervals.csv',['symbol','horizon_hours','target','recipe','block_hours','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','adjusted_lo','adjusted_hi','status','wins','ties','losses'],rows)
write('critical.csv',['block_hours','joint_valid_draws','nonconstant','constant','critical_value','starts_sha256'],critical)
write('classification.csv',['symbol','horizon_hours','target','recipe','delta','classification'],classification)
assert len(metrics)==72 and len(rows)==168 and len(classification)==56
(out/'gate.log').write_text('PASS_VOL_SCORE 72 56 168 30000 zero assessment\n')
print((out/'gate.log').read_text().strip())
