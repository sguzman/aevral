"""Independent C058 accounting replay from frozen forecasts and natural labels."""
import csv,hashlib,importlib.util,math,pathlib,sys
import numpy as np
spec=importlib.util.spec_from_file_location("refs",pathlib.Path(__file__).with_name("c056-replay.py"))
refsmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(refsmod)
FIELDS=["symbol","strategy","bps","n","gross","net","turnover","mean_weight","net_sd","drawdown","delta_full","delta_trailing"]
def metrics(o,r,v,k,bps):
 w=np.column_stack((np.zeros(len(o)),np.ones(len(o)),np.minimum(1.,.01/np.sqrt(np.maximum(v,1e-12)))))[:,k]
 starts=np.r_[True,np.diff(o)!=21600];ends=np.r_[np.diff(o)!=21600,True]
 prev=np.r_[0.,w[:-1]];prev[starts]=0.
 turn=np.abs(w-prev)+np.where(ends,w,0.)
 gross=w*np.expm1(r);net=gross-bps*1e-4*turn
 path=np.r_[0.,np.cumsum(net)];dd=np.max(np.maximum.accumulate(path)-path)
 return np.array([gross.sum(),net.sum(),turn.sum(),w.mean(),net.std(),dd]),net
def main():
 if sys.argv[1:]==["--selftest"]:
  z,_=metrics(np.array([0,43200]),np.array([.1,.1]),np.array([[0.,0.,0.]]*2),1,10)
  assert z[2]==4 and abs(z[0]-z[1]-.004)<1e-12
  print("PASS_C058_REPLAY_SYNTHETIC");return
 natural,a,b,model,primary,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
 assert refsmod.sha(natural)=="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
 refs=refsmod.prior_refs(a,b);selected={}
 with (model/"forecasts.csv").open(newline="") as f:
  for x in csv.DictReader(f):
   if (x["symbol"],x["horizon_hours"],x["target"])==("ETHUSDT","6","rv"):
    selected[int(x["origin_epoch"])]=max(math.exp(float(x["base3"])),1e-12)
 data={s:{} for s in ("BTCUSDT","ETHUSDT")}
 with natural.open(newline="") as f:
  for x in csv.DictReader(f):
   if x["partition"]!="development" or x["horizon_hours"]!="6":continue
   s=x["symbol"];o=int(x["origin_epoch"])
   if o%21600==0 and o+21600<=1735689600:
    p=refs[s,6,"rv",o];data[s][o]=(float(x["future_return"]),float(x["past_rv_6"]),p,selected[o] if s=="ETHUSDT" else p)
 keys=sorted(data["BTCUSDT"].keys() & data["ETHUSDT"].keys());assert keys
 checks=[];maximum=0.
 with primary.open(newline="") as f:
  reader=csv.reader(f);assert next(reader)==FIELDS
  for s in data:
   arr=np.array([data[s][o] for o in keys]);o=np.array(keys);r=arr[:,0];v=arr[:,1:]
   for bps in (0,5,10,25):
    vals=[metrics(o,r,v,k,bps)[0] for k in range(5)]
    for k,name in enumerate(("cash","full","trailing","prior","selected")):
     z=vals[k];expected=np.r_[z,z[1]-vals[1][1],z[1]-vals[2][1]]
     row=next(reader);assert row[:4]==[s,name,str(bps),str(len(keys))]
     actual=np.array(row[4:],float);err=np.abs(actual-expected)
     assert np.all(err<=1e-10+1e-8*np.abs(expected)),float(err.max())
     maximum=max(maximum,float(err.max()));checks.append((s,name,bps))
  assert next(reader,None) is None
 with (out/"replay.csv").open("w",newline="") as f:
  w=csv.writer(f);w.writerow(["scenarios","max_abs_discrepancy"]);w.writerow([len(checks),format(maximum,".17e")])
 print("PASS_C058_REPLAY 40 zero assessment")
if __name__=="__main__":main()
