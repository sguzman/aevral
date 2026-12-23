"""Prepare and independently verify the frozen C059 ridge model."""
import csv,hashlib,math,pathlib,sys,time
PIN="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def clock(o):
 a=o//3600%24*math.tau/24;b=(o//86400+3)%7*math.tau/7
 return [math.sin(a),math.cos(a),math.sin(b),math.cos(b)]
def features(vals,o):
 x=[]
 for ret,rv,q,tr in vals:
  x.extend([ret,math.log(max(rv,1e-12)),math.log1p(q),math.log1p(tr)])
 return x+clock(o)
def prepare(natural,out):
 assert sha(natural)==PIN
 hourly={};labels={}
 with open(natural,newline="") as f:
  for a in csv.DictReader(f):
   if a["symbol"]!="ETHUSDT" or a["partition"]!="train":continue
   o=int(a["origin_epoch"]);h=int(a["horizon_hours"])
   if h==1:hourly[o]=features([[float(a[f"past_{v}_{j}"]) for v in ("return","rv","quote","trades")] for j in (1,6,24,168)],o)
   if h==6 and o+21600<1704067200:labels[o]=math.log(max(float(a["future_rv"]),1e-12))
 with open(out,"w",newline="") as f:
  w=csv.writer(f,lineterminator="\n");w.writerow([f"x{i}" for i in range(20)]+["y"])
  n=0
  for o,y in sorted(labels.items()):
   if o-3600 in hourly:w.writerow(hourly[o-3600]+[y]);n+=1
 assert n>100000
 print("PASS_C059_PREPARE",n)
def verify(train,model,out):
 import numpy as np
 a=np.loadtxt(train,delimiter=",",skiprows=1);x=a[:,:20];y=a[:,20]
 m=x.mean(axis=0);sd=x.std(axis=0);constant=np.all(x==x[0],axis=0);m[constant]=x[0,constant];sd[constant]=0
 z=np.divide(x-m,sd,out=np.zeros_like(x),where=sd!=0);z=np.column_stack((np.ones(len(z)),z))
 g=z.T@z/len(z);g[1:,1:]+=.1*np.eye(20);rhs=z.T@y/len(z)
 l=np.linalg.cholesky(g);w=np.linalg.solve(l.T,np.linalg.solve(l,rhs))
 with open(model,newline="") as f:
  r=list(csv.DictReader(f))
 assert [int(v["index"]) for v in r]==list(range(-1,20))
 actual=np.array([float(v["coefficient"]) for v in r])
 for a,b in ((actual,w),(np.array([float(v["mean"]) for v in r[1:]]),m),(np.array([float(v["sd"]) for v in r[1:]]),sd)):
  assert np.all(np.abs(a-b)<=1e-10+1e-8*np.abs(b))
 import json,datetime
 now=int(time.time());start=((now+12*3600+21599)//21600)*21600
 pathlib.Path(out).write_text(json.dumps(dict(initialized_at=now,start=start,slots=112,step=21600,model_sha256=sha(model),training_rows=len(x),training_sha256=sha(train)),sort_keys=True,indent=2)+"\n")
 print("PASS_C059_MODEL_REPLAY",len(x),20)
if __name__=="__main__":
 if sys.argv[1]=="prepare":prepare(*sys.argv[2:])
 else:verify(*sys.argv[2:])
