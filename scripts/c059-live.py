"""C059 public-data prospective issuance and maturity processing."""
import csv,datetime as dt,hashlib,json,math,os,pathlib,sys,time,urllib.parse,urllib.request
from importlib import util
spec=util.spec_from_file_location("init",pathlib.Path(__file__).with_name("c059-init.py"))
m=util.module_from_spec(spec);spec.loader.exec_module(m)
ROOT=pathlib.Path("results/C059/prospective")
BASE="https://data-api.binance.vision/api/v3/klines"
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**kw):return None
opener=urllib.request.build_opener(NoRedirect)
def fetch(start,end):
 url=BASE+"?"+urllib.parse.urlencode(dict(symbol="ETHUSDT",interval="5m",startTime=start*1000,endTime=end*1000-1,limit=1000))
 with opener.open(urllib.request.Request(url,headers={"User-Agent":"Aevral-prospective/1.0"}),timeout=15) as f:
  assert f.status==200
  raw=f.read(2*1024*1024);assert len(raw)<2*1024*1024
 return json.loads(raw)
def bars(start,end,maxpages):
 result=[];cursor=start
 for _ in range(maxpages):
  if cursor>=end:break
  page=fetch(cursor,end);assert page and len(page)<=1000
  for r in page:
   assert int(r[0])==cursor*1000 and int(r[6])==(cursor+300)*1000-1 and cursor<end
   close=float(r[4]);quote=float(r[7]);tr=int(r[8])
   assert math.isfinite(close) and close>0 and math.isfinite(quote) and quote>=0 and tr>=0
   result.append((cursor,close,quote,tr));cursor+=300
  if cursor<end:time.sleep(1)
 assert cursor==end
 return result
def digest(a):
 return hashlib.sha256(json.dumps(a,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def readjson(p,default):
 return json.loads(p.read_text()) if p.exists() else default
def save(p,v):
 q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n");q.replace(p)
def variance(a):
 return sum(math.log(a[i][1]/a[i-1][1])**2 for i in range(1,len(a)))
def livefeatures(a,cut):
 vals=[]
 for h in (1,6,24,168):
  n=h*12;z=a[-n-1:];assert len(z)==n+1
  vals.append([math.log(z[-1][1]/z[0][1]),variance(z),sum(v[2] for v in z[1:]),sum(v[3] for v in z[1:])])
 return m.features(vals,cut),vals[1][1]
def model(x):
 with (ROOT/"model.csv").open() as f:r=list(csv.DictReader(f))
 assert [int(v["index"]) for v in r]==list(range(-1,20))
 z=float(r[0]["coefficient"])
 for v,a in zip(r[1:],x):
  sd=float(v["sd"]);z+=float(v["coefficient"])*((a-float(v["mean"]))/sd if sd else 0.)
 pred=max(math.exp(z),1e-12);assert math.isfinite(pred);return pred
def run():
 if (ROOT/"final.json").exists():return
 meta=readjson(ROOT/"meta.json",None);assert meta and m.sha(ROOT/"model.csv")==meta["model_sha256"]
 ledger=readjson(ROOT/"ledger.json",{"forecasts":{},"outcomes":{},"failures":{}})
 start=meta["start"];end=start+112*21600;now=int(time.time())
 # Only the scheduled slot may issue. Never generate a past forecast.
 cut=now//3600*3600;target=cut+3600
 if start<=target<end and target%21600==0 and 7<=now%3600//60<=20 and str(target) not in ledger["forecasts"] and str(target) not in ledger["failures"]:
  key=str(target)
  try:
   a=bars(cut-2017*300,cut,3);assert len(a)==2017
   x,base=livefeatures(a,cut);pred=model(x);issued=int(time.time())
   assert issued<target and issued//3600*3600==cut and 7<=issued%3600//60<=20
   ledger["forecasts"][key]=dict(issued_at=issued,feature_cutoff=cut,target_start=target,target_end=target+21600,ridge=pred,trailing=max(base,1e-12),source_sha256=digest(a),model_sha256=meta["model_sha256"],run_id=os.environ["GITHUB_RUN_ID"])
  except Exception as e:ledger["failures"][key]="issue_"+type(e).__name__
 # Fetch each matured outcome at most once. Check original workflow completed
 # successfully before target start using GitHub's run completion timestamp.
 for key,f in sorted(ledger["forecasts"].items()):
  t=int(key)
  if t != (now//21600)*21600-21600 or key in ledger["outcomes"]:continue
  try:
   req=urllib.request.Request("https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/actions/runs/"+str(f["run_id"]),headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","User-Agent":"Aevral-C059"})
   with opener.open(req,timeout=15) as response:run=json.load(response)
   done=dt.datetime.fromisoformat(run["updated_at"].replace("Z","+00:00")).timestamp()
   assert run["status"]=="completed" and run["conclusion"]=="success" and done<t and f["issued_at"]<t
   a=bars(t-300,t+21600,1);assert len(a)==73
   y=variance(a);assert math.isfinite(y)
   ledger["outcomes"][key]=dict(variance=y,source_sha256=digest(a),observed_at=int(time.time()),issue_run_completed_at=int(done))
  except Exception as e:ledger["outcomes"][key]=dict(unavailable=type(e).__name__)
 save(ROOT/"ledger.json",ledger)
 if now>=end and not (ROOT/"final.json").exists():
  finalize(meta,ledger)
def finalize(meta,ledger):
 import numpy as np
 slots=meta["start"]+np.arange(112,dtype=np.int64)*21600
 d=np.full(112,np.nan);rows=[]
 def loss(y,p):
  r=max(y,1e-12)/p;return r-math.log(r)-1
 for i,t in enumerate(slots):
  key=str(t);f=ledger["forecasts"].get(key);v=ledger["outcomes"].get(key,{})
  if not f or "variance" not in v:continue
  y=v["variance"];a=loss(y,f["ridge"]);b=loss(y,f["trailing"]);d[i]=a-b;rows.append((a,b))
 n=len(rows);ci=None
 if n:
  rng=np.random.Generator(np.random.PCG64(20261212));means=[]
  for _ in range(10000):
   starts=rng.integers(0,112,size=4);ix=((starts[:,None]+np.arange(28))%112).ravel()
   v=d[ix];means.append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
  valid=np.array(means);valid=valid[np.isfinite(valid)]
  if len(valid)>=9500:ci=np.quantile(valid,[.025,.975]).tolist()
 report=dict(slots=112,matched=n,coverage=n/112,conclusive=bool(n>=101 and ci is not None),ridge_mean_qlike=float(np.mean(rows,axis=0)[0]) if n else None,trailing_mean_qlike=float(np.mean(rows,axis=0)[1]) if n else None,mean_delta=float(np.nanmean(d)) if n else None,block_bootstrap_95=ci,model_sha256=meta["model_sha256"],ledger_sha256=m.sha(ROOT/"ledger.json"),finalized_at=int(time.time()))
 save(ROOT/"final.json",report)
if __name__=="__main__":run()
