"""C053 frozen development-only rare-event scores and joint block bootstrap."""
import csv,datetime,hashlib,math,pathlib,sys
import numpy as np

targets,thresholds,pred,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784;START=1704067200;DRAWS=10000
HS=(1,6,24,168);SYMS=("BTCUSDT","ETHUSDT")
EVENT=("lower_return","upper_return","drawdown","large_move")
RS=("empirical_static","calendar_rate","empirical_persistence","empirical_multiscale","ridge_event")
TRAIN_N=(32289,32214,31944,29880)
tasks=[(s,h,e) for s in SYMS for h in HS for e in EVENT]
contrasts=[(*key,r) for key in tasks for r in RS[1:]]
CNUM=len(contrasts);assert CNUM==128 and np.__version__=="2.3.5"
def write(name,header,rows):
 with (out/name).open("w",newline="") as f:
  w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
actual={(s,h):np.empty((N-h,3)) for s in SYMS for h in HS}
used={k:np.zeros(len(v),dtype=bool) for k,v in actual.items()}
with targets.open(newline="") as f:
 it=csv.reader(f);assert next(it)==["symbol","partition","horizon_hours","origin_epoch","future_return","future_drawdown","future_large_move"]
 last=None
 for row in it:
  assert len(row)==7
  if row[1]=="train":continue
  assert row[1]=="development"
  s,h,o=row[0],int(row[2]),int(row[3]);i=(o-START)//3600
  assert s in SYMS and h in HS and (o-START)%3600==0 and 0<=i<N-h
  k=(SYMS.index(s),HS.index(h),o);assert last is None or k>last;last=k
  assert not used[s,h][i];used[s,h][i]=True
  actual[s,h][i]=[float(v) for v in row[4:]]
for k,v in actual.items():assert used[k].all() and np.isfinite(v).all() and (v[:,1:]>=0).all()
th={}
with thresholds.open(newline="") as f:
 it=csv.reader(f);assert next(it)==["symbol","horizon_hours","event","train_n","rank","threshold","location","event_n","tie_n","rate"]
 for s,h,e in tasks:
  row=next(it);assert len(row)==10 and row[:3]==[s,str(h),e]
  n,rank,ne,tie=int(row[3]),int(row[4]),int(row[7]),int(row[8])
  q,mu,rate=map(float,(row[5],row[6],row[9]))
  assert n==TRAIN_N[HS.index(h)] and rank==(n*(5 if e==EVENT[0] else 95)+99)//100-1
  assert 0<ne<n and 0<tie<=n-ne and rate==ne/n and np.isfinite([q,mu,rate]).all()
  th[s,h,e]=(q,n,ne,rate)
 assert next(it,None) is None
month=np.array([datetime.datetime.fromtimestamp(START+i*3600,datetime.timezone.utc).month for i in range(N)])
metrics=[];reliability=[];concentration=[];months=[];attribution=[]
delta=np.zeros((N,CNUM));mask=np.zeros_like(delta);base=[];counts=[];signs=[];deg={}
total=0
with pred.open(newline="") as f:
 it=csv.reader(f);assert next(it)==["symbol","horizon_hours","event","origin_epoch","recipe","probability","event_count"]
 for s,h,e in tasks:
  key=(s,h,e);n=N-h;q,tn,tne,rate=th[key]
  y=actual[s,h][:,0 if e in EVENT[:2] else EVENT.index(e)-1]
  event=y<q if e==EVENT[0] else y>q
  tie=y==q;ne=int(event.sum());nt=int(tie.sum());er=ne/n
  deg[key]=ne==0 or ne==n
  concentration.append((*key,n,ne,nt,len(np.unique(np.flatnonzero(event)//168)),(n+167)//168))
  for m in range(1,13):
   take=month[:n]==m
   months.append((*key,m,int(take.sum()),int(event[take].sum()),int(tie[take].sum())))
  p=np.empty((n,5))
  for i in range(n):
   for j,r in enumerate(RS):
    row=next(it);assert len(row)==7 and row[:5]==[s,str(h),e,str(START+3600*i),r]
    v=float(row[5]);assert math.isfinite(v) and 0<=v<=1
    if j in (0,2,3):
     c=int(row[6]);assert 0<=c<=tn and v==c/tn
     if j==0:assert c==tne and v==rate
    else:assert row[6]==""
    p[i,j]=v;total+=1
  d=p-event[:,None];loss=d*d;brier=loss.mean(axis=0)
  for j,r in enumerate(RS):
   mp=float(p[:,j].mean());b=float(brier[j])
   metrics.append((*key,r,n,ne,n-ne,nt,er,mp,mp-er,b,float((brier[0]-b)/brier[0]) if brier[0]>0 else "",deg[key]))
   bins=np.minimum((10*p[:,j]).astype(int),9)
   for z in range(10):
    take=bins==z;cnt=int(take.sum())
    reliability.append((*key,r,z,cnt,float(p[take,j].mean()) if cnt else "",float(event[take].mean()) if cnt else ""))
  attribution.append((*key,RS[3],RS[2],n,float((loss[:,3]-loss[:,2]).mean())))
  for j,r in enumerate(RS[1:],1):
   i=len(base);assert contrasts[i]==(*key,r)
   d=loss[:,j]-loss[:,0];delta[:n,i]=d;mask[:n,i]=1
   base.append(float(d.mean()));counts.append(n);signs.append((int((d<0).sum()),int((d==0).sum()),int((d>0).sum())))
 assert next(it,None) is None
assert total==1397480 and len(base)==128
base=np.array(base);counts=np.array(counts)
constant=np.array([np.all(delta[:n,i]==delta[0,i]) for i,n in enumerate(counts)])
dp=np.vstack([np.zeros((1,CNUM)),np.cumsum(np.concatenate([delta,delta]),axis=0)])
mp=np.vstack([np.zeros((1,CNUM)),np.cumsum(np.concatenate([mask,mask]),axis=0)])
rows=[];critical=[];uppers={}
for L in (168,336,672):
 k=math.ceil(N/L);lengths=[L]*(k-1)+[N-(k-1)*L]
 starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(DRAWS,k),dtype=np.int64)
 digest=hashlib.sha256(starts.astype('<i8').tobytes(order='C')).hexdigest()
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
classification=[(*row,deg[row[:3]]) for row in classification]
write("metrics.csv",["symbol","horizon_hours","event","recipe","n","event_n","non_event_n","tie_n","event_rate","mean_probability","calibration_bias","brier","relative_brier_reduction","degenerate"],metrics)
write("reliability.csv",["symbol","horizon_hours","event","recipe","bin","n","mean_probability","event_rate"],reliability)
write("concentration.csv",["symbol","horizon_hours","event","n","event_n","tie_n","occupied_168h_blocks","eligible_168h_blocks"],concentration)
write("months.csv",["symbol","horizon_hours","event","month","n","event_n","tie_n"],months)
write("attribution.csv",["symbol","horizon_hours","event","candidate","reference","n","delta"],attribution)
write("intervals.csv",["symbol","horizon_hours","event","recipe","block_hours","primary","n","valid_draws","delta","bootstrap_sd","nominal_lo","nominal_hi","adjusted_lo","adjusted_hi","status","wins","ties","losses"],rows)
write("critical.csv",["block_hours","joint_valid_draws","nonconstant","constant","critical_value","starts_sha256"],critical)
write("classification.csv",["symbol","horizon_hours","event","recipe","delta","classification","degenerate"],classification)
assert tuple(map(len,(metrics,reliability,concentration,months,attribution,classification,rows)))==(160,1600,32,384,32,128,384)
gate="PASS_TAIL_SCORE 160 1600 32 384 32 128 384 30000 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
