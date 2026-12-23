"""Independent C057 fold, forecast and stacking replay."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,hashlib,itertools,math,pathlib,sys,importlib.util
import numpy as np
SY=("BTCUSDT","ETHUSDT");HS=(1,6,24);TS=("rv","quote","trades")
F22,F23,DEV=1640995200,1672531200,1704067200
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in (1,6,24,168) for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p,header):
 with open(p,encoding="ascii",newline="") as f:
  r=csv.reader(f);assert next(r)==header
  yield from r
def near(a,b):
 assert np.isfinite(a).all() and np.isfinite(b).all()
 assert np.all(np.abs(a-b)<=1e-10+1e-8*np.abs(b)),float(np.max(np.abs(a-b)))
 return float(np.max(np.abs(a-b)))
def bucket(o):return o//3600%24+24*((o//86400+3)%7)
def inv(z,t):return np.maximum(np.exp(z),1e-12) if t==0 else np.maximum(np.expm1(z),0)
def panel(p):
 groups={}
 for a in read(p,HEADER):
  s,part,h,o=a[0],a[1],int(a[2]),int(a[3])
  assert part in ("train","development")
  if h not in HS:continue
  assert (o+h*3600<DEV) if part=="train" else o>=DEV
  x=[]
  for k in range(4):
   q=6+4*k;x.extend([float(a[q]),math.log(max(float(a[q+1]),1e-12)),math.log1p(float(a[q+2])),math.log1p(int(a[q+3]))])
  u=o//3600%24*math.tau/24;v=(o//86400+3)%7*math.tau/7
  x.extend([math.sin(u),math.cos(u),math.sin(v),math.cos(v)])
  p0=[float(a[7]),float(a[8]),int(a[9])]
  if part=="train":y=[math.log(max(float(a[23]),1e-12)),math.log1p(float(a[24])),math.log1p(int(a[25]))]
  else:
   assert a[22:]==["0"]*4;y=[0.]*3
  groups.setdefault((s,h,part),[]).append((o,x,p0,y))
 return {k:tuple(np.asarray(v) for v in zip(*rows)) for k,rows in groups.items()}
def predict(train,ev,h,t):
 o,x,p,y=train;oe,xe,pe,_=ev;y=y[:,t]
 m=x.mean(axis=0);sd=x.std(axis=0);const=np.all(x==x[0],axis=0);m[const]=x[0,const];sd[const]=0
 def design(a):
  z=np.divide(a-m,sd,out=np.zeros_like(a),where=sd!=0)
  return np.column_stack((np.ones(len(z)),z))
 a=design(x);e=design(xe);b=bucket(o);be=bucket(oe)
 season=(np.bincount(b,weights=y,minlength=168)+24*y.mean())/(np.bincount(b,minlength=168)+24)
 yy=y-season[b] if t else y
 g=a.T@a/len(a);g[1:,1:]+=.1*np.eye(20);rhs=a.T@yy/len(a)
 l=np.linalg.cholesky(g);coef=np.linalg.solve(l.T,np.linalg.solve(l,rhs))
 near(g@coef,rhs)
 z=e@coef+(season[be] if t else 0)
 raw=pe[:,t]*h
 persistence=np.log(np.maximum(raw,1e-12)) if t==0 else np.log1p(raw)
 return np.column_stack((persistence,season[be],z))
def weights(z,y):
 # Independently solve equality-constrained systems on simplex faces.
 best=None;bestloss=float("inf")
 for mask in range(1,8):
  ix=[i for i in range(3) if mask>>i&1];a=z[:,ix]
  g=a.T@a/len(a)+.1*np.eye(len(ix));b=a.T@y/len(a)+.1/3
  k=np.zeros((len(ix)+1,len(ix)+1));k[:-1,:-1]=g;k[-1,:-1]=1;k[:-1,-1]=1
  w=np.linalg.solve(k,np.r_[b,1.])[:-1]
  if np.any(w<0):continue
  full=np.zeros(3);full[ix]=w
  obj=np.mean((z@full-y)**2)+.1*np.sum((full-1/3)**2)
  if obj<bestloss:bestloss=obj;best=full
 assert best is not None;return best
def subset(g,mask):return tuple(a[mask] for a in g)
def main():
 blind,model,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True);groups=panel(blind)
 fo=read(model/"forecasts.csv",["symbol","horizon_hours","target","origin_epoch","base1","base2","base3","equal","stack"])
 oo=read(model/"oof.csv",["symbol","horizon_hours","target","origin_epoch","fold","base1","base2","base3"])
 ww=read(model/"weights.csv",["symbol","horizon_hours","target","n","weight1","weight2","weight3"])
 err=0.;nf=no=0
 for s,h,t in itertools.product(SY,HS,range(3)):
  tr=groups[s,h,"train"];dev=groups[s,h,"development"];zs=[];ys=[]
  for lo,hi in ((F22,F23),(F23,DEV)):
   train=subset(tr,tr[0]+h*3600<lo);val=subset(tr,(tr[0]>=lo)&(tr[0]+h*3600<hi))
   z=predict(train,val,h,t);zs.append(z);ys.append(val[3][:,t])
   for o,v in zip(val[0],z):
    r=next(oo);assert r[:5]==[s,str(h),TS[t],str(int(o)),str(lo)]
    err=max(err,near(np.array(r[5:],float),v));no+=1
  z=np.concatenate(zs);y=np.concatenate(ys);w=weights(z,y)
  r=next(ww);assert r[:4]==[s,str(h),TS[t],str(len(y))]
  err=max(err,near(np.array(r[4:],float),w))
  final=predict(subset(tr,tr[0]+h*3600<DEV),dev,h,t)
  expected=np.column_stack((final,final.mean(axis=1),final@w))
  for o,v in zip(dev[0],expected):
   r=next(fo);assert r[:4]==[s,str(h),TS[t],str(int(o))]
   err=max(err,near(np.array(r[4:],float),v));nf+=1
 assert next(fo,None) is next(oo,None) is next(ww,None) is None
 with (out/"replay.csv").open("w") as f: f.write(f"oof_rows,forecast_rows,max_abs_discrepancy\n{no},{nf},{err:.17e}\n")
 with (out/"fingerprints.csv").open("w") as f:
  f.write("artifact,sha256\n")
  for p in [blind,*[model/n for n in ("forecasts.csv","weights.csv","oof.csv")]]:f.write(f"{p.name},{sha(p)}\n")
 print(f"PASS_C057_REPLAY {no} {nf} 18 zero assessment")
if __name__=="__main__":main()
