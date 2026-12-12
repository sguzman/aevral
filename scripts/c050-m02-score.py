"""C050 M02 primary development-only distribution score and simultaneous intervals."""
import csv, hashlib, math, pathlib, sys
import numpy as np
from scipy import stats

panel,pred,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784; START=1704067200; B=10000
SYMS=('BTCUSDT','ETHUSDT'); HS=(1,6,24,168)
RS=('normal_static','t5_static','empirical_static','normal_persistence','normal_multiscale','t5_multiscale','empirical_multiscale')
Q=(10,25,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,975,990)
levels=np.array(Q)/1000
tasks=[(s,h) for s in SYMS for h in HS]
contrasts=[(*k,r) for k in tasks for r in RS[1:]]
C=len(contrasts); assert C==48
assert np.__version__=='2.3.5'
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
actual={k:np.full(N,np.nan) for k in tasks}
with panel.open() as f:
 for r in csv.DictReader(f):
  if r['partition']!='development':continue
  s,h=r['symbol'],int(r['horizon_hours']);o=int(r['origin_epoch']);i=(o-START)//3600
  assert (o-START)%3600==0 and 0<=i<N-h and np.isnan(actual[s,h][i])
  actual[s,h][i]=float(r['future_return'])
for (s,h),y in actual.items():assert np.isfinite(y[:N-h]).all() and np.isnan(y[N-h:]).all()
metrics=[];quantiles=[];coverage=[];reliability=[];attribution=[]
delta=np.zeros((N,C));mask=np.zeros((N,C));base=[];counts=[];signs=[]
with pred.open(newline='') as f:
 reader=csv.reader(f)
 assert next(reader)==['symbol','horizon_hours','recipe','origin_epoch','location','scale','p_positive']+[f'q{q:03}' for q in Q]
 for s,h in tasks:
  n=N-h; y=actual[s,h][:n]; a=np.empty((n,7,26))
  for i in range(n):
   for j,r in enumerate(RS):
    row=next(reader)
    assert len(row)==30 and row[:4]==[s,str(h),r,str(START+3600*i)]
    assert (row[4:6]==['','']) if j==2 else bool(row[4] and row[5])
    a[i,j]=[float(x) if x else np.nan for x in row[4:]]
  p=a[:,:,2]; q=a[:,:,3:]; e=y[:,None,None]-q
  assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
  assert np.isfinite(q).all() and (np.diff(q,axis=2)>=0).all()
  pin=np.maximum(levels*e,(levels-1)*e)
  loss=pin.mean(axis=2); event=y>0
  for j,r in enumerate(RS):
   prob=p[:,j]; brier=np.mean((prob-event)**2)
   if j in (2,6):nld=''
   else:
    loc,scale=a[:,j,0],a[:,j,1]
    assert np.isfinite(loc).all() and np.isfinite(scale).all() and (scale>0).all()
    dist=stats.t(df=5) if j in (1,5) else stats.norm
    nld=float(np.mean(-dist.logpdf((y-loc)/scale)+np.log(scale)))
    assert math.isfinite(nld)
   metrics.append((s,h,r,n,float(loss[:,j].mean()),float(brier),nld))
   for k,l in enumerate(Q):
    quantiles.append((s,h,r,l,n,float(pin[:,j,k].mean()),float(np.mean(y<q[:,j,k])),float(np.mean(y<=q[:,j,k]))))
   for nominal,lo,hi in ((50,250,750),(80,100,900),(90,50,950),(95,25,975),(98,10,990)):
    lower,upper=q[:,j,Q.index(lo)],q[:,j,Q.index(hi)]
    coverage.append((s,h,r,nominal,n,float(np.mean((y>=lower)&(y<=upper))),float(np.mean(upper-lower))))
   bins=np.minimum((10*prob).astype(int),9)
   for b in range(10):
    take=bins==b; count=int(take.sum())
    reliability.append((s,h,r,b,count,float(prob[take].mean()) if count else '',float(event[take].mean()) if count else ''))
  for j,k in ((3,0),(4,0),(5,1),(6,2)):
   attribution.append((s,h,RS[j],RS[k],n,float(np.mean(loss[:,j]-loss[:,k]))))
  for j,r in enumerate(RS[1:],1):
   i=len(base);d=loss[:,j]-loss[:,0];delta[:n,i]=d;mask[:n,i]=1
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
write('metrics.csv',['symbol','horizon_hours','recipe','n','mean_pinball','brier','mean_negative_log_density'],metrics)
write('quantiles.csv',['symbol','horizon_hours','recipe','q_thousand','n','mean_pinball','p_below','p_at_or_below'],quantiles)
write('coverage.csv',['symbol','horizon_hours','recipe','nominal_percent','n','coverage','mean_width'],coverage)
write('reliability.csv',['symbol','horizon_hours','recipe','bin','n','mean_probability','event_rate'],reliability)
write('attribution.csv',['symbol','horizon_hours','candidate','same_family_static','n','mean_pinball_delta'],attribution)
write('intervals.csv',['symbol','horizon_hours','recipe','block_hours','primary','n','valid_draws','delta','bootstrap_sd','nominal_lo','nominal_hi','adjusted_lo','adjusted_hi','status','wins','ties','losses'],rows)
write('critical.csv',['block_hours','joint_valid_draws','nonconstant','constant','critical_value','starts_sha256'],critical)
write('classification.csv',['symbol','horizon_hours','recipe','delta','classification'],classification)
assert (len(metrics),len(quantiles),len(coverage),len(reliability),len(attribution),len(rows),len(classification))==(56,1288,280,560,32,144,48)
gate='PASS_DIST_SCORE 56 1288 280 560 32 48 144 30000 zero assessment'
(out/'gate.log').write_text(gate+'\n');print(gate)
