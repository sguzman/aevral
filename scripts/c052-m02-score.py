"""C052 development-only point and directional probability score and shared bootstrap."""
import csv,hashlib,math,pathlib,sys
import numpy as np

panel,pred,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784;START=1704067200;DRAWS=10000
HS=(1,6,24,168);TASK=("BTCUSDT","ETHUSDT","spread")
RS=("zero_half","mean_rate","calendar","ridge_own","ridge_joint","ridge_scaled_joint")
HEAD=("point","direction");REF=(0,1)
PAIRS=(((2,1),(3,1),(4,1),(5,1),(3,2),(4,3),(5,4)),((2,0),(3,0),(4,0),(5,0),(3,2),(4,3),(5,4)))
contrasts=[(t,h,head,r) for t in TASK for h in HS for k,head in enumerate(HEAD) for j,r in enumerate(RS) if j!=REF[k]]
CNUM=len(contrasts);assert CNUM==120 and np.__version__=="2.3.5"
def write(name,header,rows):
 with (out/name).open("w",newline="") as f:
  w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
actual={(t,h):np.full(N-h,np.nan) for t in TASK[:2] for h in HS}
header=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
with panel.open(newline="") as f:
 it=csv.DictReader(f);assert it.fieldnames==header
 for r in it:
  if r["partition"] in ("train","assessment"):continue
  assert r["partition"]=="development"
  t,h,o=r["symbol"],int(r["horizon_hours"]),int(r["origin_epoch"])
  i=(o-START)//3600
  assert t in TASK[:2] and h in HS and (o-START)%3600==0 and 0<=i<N-h
  assert np.isnan(actual[t,h][i]);v=float(r["future_return"]);assert np.isfinite(v)
  actual[t,h][i]=v
for v in actual.values():assert np.isfinite(v).all()
for h in HS:actual["spread",h]=actual["BTCUSDT",h]-actual["ETHUSDT",h]
metrics=[];reliability=[];attribution=[]
delta=np.zeros((N,CNUM));mask=np.zeros_like(delta);base=[];counts=[];signs=[]
total=0
with pred.open(newline="") as f:
 it=csv.reader(f);assert next(it)==["task","horizon_hours","origin_epoch","recipe","point","probability"]
 for t in TASK:
  for h in HS:
   n=N-h;y=actual[t,h];event=y>0
   a=np.empty((n,6,2))
   for i in range(n):
    for j,r in enumerate(RS):
     row=next(it);assert len(row)==6 and row[:4]==[t,str(h),str(START+3600*i),r]
     a[i,j]=[float(v) for v in row[4:]];total+=1
   assert np.isfinite(a).all() and ((a[:,:,1]>=0)&(a[:,:,1]<=1)).all()
   m,p=a[:,:,0],a[:,:,1]
   assert (m[:,0]==0).all() and (p[:,0]==.5).all()
   assert (m[:,1]==m[0,1]).all() and (p[:,1]==p[0,1]).all()
   e=m-y[:,None];d=p-event[:,None]
   loss=(e*e,d*d)
   for j,r in enumerate(RS):
    mse=float(loss[0][:,j].mean())
    metrics.append((t,h,r,n,mse,float(np.abs(e[:,j]).mean()),math.sqrt(mse),float(e[:,j].mean()),float((np.sign(m[:,j])==np.sign(y)).mean()),float(loss[1][:,j].mean()),float(((p[:,j]>.5)==event).mean()),float(event.mean()),int(event.sum()),int((y<0).sum()),int((y==0).sum())))
    bins=np.minimum((10*p[:,j]).astype(int),9)
    for b in range(10):
     take=bins==b;cnt=int(take.sum())
     reliability.append((t,h,r,b,cnt,float(p[take,j].mean()) if cnt else "",float(event[take].mean()) if cnt else ""))
   for k,head in enumerate(HEAD):
    for j,l in PAIRS[k]:
     attribution.append((t,h,head,RS[j],RS[l],n,float((loss[k][:,j]-loss[k][:,l]).mean())))
    for j,r in enumerate(RS):
     if j==REF[k]:continue
     i=len(base);assert contrasts[i]==(t,h,head,r)
     d=loss[k][:,j]-loss[k][:,REF[k]];delta[:n,i]=d;mask[:n,i]=1
     base.append(float(d.mean()));counts.append(n);signs.append((int((d<0).sum()),int((d==0).sum()),int((d>0).sum())))
 assert next(it,None) is None
assert total==628866 and len(base)==120
base=np.array(base);counts=np.array(counts)
constant=np.array([np.all(delta[:n,i]==delta[0,i]) for i,n in enumerate(counts)])
dp=np.vstack([np.zeros((1,CNUM)),np.cumsum(np.concatenate([delta,delta]),axis=0)])
mp=np.vstack([np.zeros((1,CNUM)),np.cumsum(np.concatenate([mask,mask]),axis=0)])
rows=[];critical=[];uppers={}
for L in (168,336,672):
 k=math.ceil(N/L);lengths=[L]*(k-1)+[N-(k-1)*L]
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(DRAWS,k),dtype=np.int64)
 digest=hashlib.sha256(starts.astype('<i8').tobytes(order='CNUM')).hexdigest()
 boot=np.empty((DRAWS,CNUM))
 for a in range(0,DRAWS,128):
  z=starts[a:a+128];num=np.zeros((len(z),CNUM));den=np.zeros_like(num)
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
write('metrics.csv',['task','horizon_hours','recipe','n','mse','mae','rmse','bias','sign_accuracy','brier','binary_accuracy','event_rate','positive_n','negative_n','zero_n'],metrics)
write('reliability.csv',['task','horizon_hours','recipe','bin','n','mean_probability','event_rate'],reliability)
write('attribution.csv',['task','horizon_hours','head','candidate','reference','n','delta'],attribution)
write('intervals.csv',['task','horizon_hours','head','recipe','block_hours','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','adjusted_lo','adjusted_hi','status','wins','ties','losses'],rows)
write('critical.csv',['block_hours','joint_valid_draws','nonconstant','constant','critical_value','starts_sha256'],critical)
write('classification.csv',['task','horizon_hours','head','recipe','delta','classification'],classification)
assert (len(metrics),len(reliability),len(attribution),len(classification),len(rows))==(72,720,168,120,360)
gate='PASS_DIRECTION_SCORE 72 720 168 120 360 30000 zero assessment'
(out/'gate.log').write_text(gate+'\n');print(gate)
