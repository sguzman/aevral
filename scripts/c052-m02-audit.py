"""C052 independent scalar scoring and direct-index shared-block multiplicity replay."""
import collections,csv,hashlib,math,pathlib,sys
import numpy as np

panel,pred,scored,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784;START=1704067200;DRAWS=10000
HS=(1,6,24,168);TASK=("BTCUSDT","ETHUSDT","spread")
RS=("zero_half","mean_rate","calendar","ridge_own","ridge_joint","ridge_scaled_joint")
HEAD=("point","direction");REF=(0,1)
PAIRS=(((2,1),(3,1),(4,1),(5,1),(3,2),(4,3),(5,4)),((2,0),(3,0),(4,0),(5,0),(3,2),(4,3),(5,4)))
CONTRASTS=[(t,h,head,r) for t in TASK for h in HS for k,head in enumerate(HEAD) for j,r in enumerate(RS) if j!=REF[k]]
CNUM=len(CONTRASTS)
assert CNUM==120 and np.__version__=="2.3.5"
checks=collections.Counter();errors=collections.defaultdict(float)
def close(name,a,b):
    a,b=float(a),float(b);e=abs(a-b)
    assert math.isfinite(a) and math.isfinite(b) and e<=1e-10+1e-8*abs(b),f"{name}: {a} vs {b}"
    checks[name]+=1;errors[name]=max(errors[name],e)
def exact(name,a,b):
    assert int(a)==int(b),f"{name}: {a} vs {b}"
    checks[name]+=1
def sign(x):return 1 if x>0 else -1 if x<0 else 0
def avg(v):return math.fsum(v)/len(v)
def squared_residual(f,y):
    e=f-y
    return e*e
def load_csv(name,key,n):
    with (scored/name).open(newline="") as f:rows=list(csv.DictReader(f))
    d={key(r):r for r in rows}
    assert len(rows)==len(d)==n,(name,len(rows),len(d),n)
    return d
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
metrics=load_csv("metrics.csv",lambda r:(r["task"],int(r["horizon_hours"]),r["recipe"]),72)
reliability=load_csv("reliability.csv",lambda r:(r["task"],int(r["horizon_hours"]),r["recipe"],int(r["bin"])),720)
attribution=load_csv("attribution.csv",lambda r:(r["task"],int(r["horizon_hours"]),r["head"],r["candidate"],r["reference"]),168)
intervals=load_csv("intervals.csv",lambda r:(r["task"],int(r["horizon_hours"]),r["head"],r["recipe"],int(r["block_hours"])),360)
critical=load_csv("critical.csv",lambda r:int(r["block_hours"]),3)
classes=load_csv("classification.csv",lambda r:(r["task"],int(r["horizon_hours"]),r["head"],r["recipe"]),120)
expected_header=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
actual={(t,h):[None]*(N-h) for t in TASK[:2] for h in HS}
with panel.open(newline="") as f:
    it=csv.DictReader(f);assert it.fieldnames==expected_header
    for r in it:
        part=r["partition"]
        if part in ("train","assessment"):continue
        assert part=="development"
        t,h,o=r["symbol"],int(r["horizon_hours"]),int(r["origin_epoch"])
        assert t in TASK[:2] and h in HS
        i=(o-START)//3600
        assert (o-START)%3600==0 and 0<=i<N-h
        assert int(r["hour_utc"])==o//3600%24 and int(r["weekday_utc"])==(o//86400+3)%7
        assert actual[t,h][i] is None
        y=float(r["future_return"]);assert math.isfinite(y);actual[t,h][i]=y
for key,values in actual.items():assert all(v is not None for v in values),key
assert sum(map(len,actual.values()))==69874
for h in HS:actual["spread",h]=[a-b for a,b in zip(actual["BTCUSDT",h],actual["ETHUSDT",h])]
assert len(actual)==12 and sum(map(len,actual.values()))==104811

predictions={};total=0
with pred.open(newline="") as f:
    it=csv.reader(f);assert next(it)==["task","horizon_hours","origin_epoch","recipe","point","probability"]
    for t in TASK:
        for h in HS:
            n=N-h;a=np.empty((n,6,2),dtype=np.float64)
            for i in range(n):
                for j,rname in enumerate(RS):
                    row=next(it)
                    assert len(row)==6 and row[:4]==[t,str(h),str(START+3600*i),rname]
                    a[i,j,0]=float(row[4]);a[i,j,1]=float(row[5]);total+=1
            assert np.isfinite(a).all() and ((a[:,:,1]>=0)&(a[:,:,1]<=1)).all()
            predictions[t,h]=a
    assert next(it,None) is None
assert total==628866

metric_checks=0;reliability_checks=0;attribution_checks=0
delta=np.zeros((N,CNUM),dtype=np.float64);base=[];ns=[];signs=[];keys=[]
for t in TASK:
    for h in HS:
        n=N-h;y=actual[t,h];event=[v>0 for v in y];a=predictions[t,h]
        point_losses=[[ squared_residual(float(a[i,j,0]),float(y[i])) for i in range(n)] for j in range(6)]
        prob_losses=[[ squared_residual(float(a[i,j,1]),1. if event[i] else 0.) for i in range(n)] for j in range(6)]
        losses=(point_losses,prob_losses)
        for j,rname in enumerate(RS):
            pe=[float(a[i,j,0])-float(y[i]) for i in range(n)]
            pp=[float(a[i,j,1])-(1. if event[i] else 0.) for i in range(n)]
            r=metrics[t,h,rname]
            for field,value in (
                ("mse",avg(point_losses[j])),("mae",avg(list(map(abs,pe)))),
                ("rmse",math.sqrt(avg(point_losses[j]))),("bias",avg(pe)),
                ("sign_accuracy",sum(sign(float(a[i,j,0]))==sign(float(y[i])) for i in range(n))/n),
                ("brier",avg(prob_losses[j])),
                ("binary_accuracy",sum((float(a[i,j,1])>.5)==event[i] for i in range(n))/n),
                ("event_rate",sum(event)/n)):
                close("metric_"+field,value,r[field]);metric_checks+=1
            for field,value in (("n",n),("positive_n",sum(event)),("negative_n",sum(v<0 for v in y)),("zero_n",sum(v==0 for v in y))):
                exact("metric_"+field,r[field],value);metric_checks+=1
            bins=[min(int(float(a[i,j,1])*10),9) for i in range(n)]
            for b in range(10):
                vals=[i for i in range(n) if bins[i]==b]
                rr=reliability[t,h,rname,b]
                exact("reliability_n",rr["n"],len(vals));reliability_checks+=1
                if vals:
                    close("reliability_probability",avg([float(a[i,j,1]) for i in vals]),rr["mean_probability"])
                    close("reliability_event_rate",sum(event[i] for i in vals)/len(vals),rr["event_rate"])
                    reliability_checks+=2
                else:
                    assert rr["mean_probability"]=="" and rr["event_rate"]==""
        for k,head in enumerate(HEAD):
            for j,l in PAIRS[k]:
                d=[losses[k][j][i]-losses[k][l][i] for i in range(n)]
                r=attribution[t,h,head,RS[j],RS[l]]
                exact("attribution_n",r["n"],n);close("attribution_delta",avg(d),r["delta"]);attribution_checks+=2
            for j,rname in enumerate(RS):
                if j==REF[k]:continue
                idx=len(keys);key=(t,h,head,rname)
                assert CONTRASTS[idx]==key
                d=[losses[k][j][i]-losses[k][REF[k]][i] for i in range(n)]
                delta[:n,idx]=d
                keys.append(key);base.append(avg(d));ns.append(n)
                signs.append((sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d)))
assert len(keys)==CNUM and metric_checks==72*12 and reliability_checks>=720 and attribution_checks==168*2
base=np.asarray(base,dtype=np.float64);ns=np.asarray(ns,dtype=np.int64)
constant=np.asarray([np.all(delta[:n,i]==delta[0,i]) for i,n in enumerate(ns)])
D=delta.copy();non=~constant
upper=collections.defaultdict(list);critical_checks=0;interval_checks=0
for L in (168,336,672):
    k=(N+L-1)//L
    starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(DRAWS,k),dtype=np.int64)
    starts_hash=hashlib.sha256(starts.astype("<i8").tobytes(order="C")).hexdigest()
    c=critical[L]
    assert c["starts_sha256"]==starts_hash
    boot=np.empty((DRAWS,CNUM),dtype=np.float64)
    offsets=np.arange(L,dtype=np.int64)
    for start in range(0,DRAWS,64):
        z=starts[start:start+64]
        indices=((z[:,:,None]+offsets[None,None,:])%N).reshape(len(z),-1)[:,:N]
        weights=np.asarray([np.bincount(row,minlength=N) for row in indices],dtype=np.float64)
        assert np.all(weights.sum(axis=1)==N)
        sums=weights@D
        den_by_n={int(n):weights[:,:int(n)].sum(axis=1) for n in set(ns)}
        den=np.column_stack([den_by_n[int(n)] for n in ns])
        block=boot[start:start+len(z)]
        block.fill(np.nan)
        np.divide(sums,den,out=block,where=den>0)
    valid=np.isfinite(boot).sum(axis=0)
    assert np.all(valid>=9500)
    boot[:,constant]=base[constant]
    sd=np.nanstd(boot,axis=0,ddof=1);sd[constant]=0.
    assert np.all(sd[non]>0)
    joint=np.isfinite(boot[:,non]).all(axis=1)
    assert joint.sum()>=9500
    if non.any():
        standardized=np.max(np.abs((boot[joint][:,non]-base[non])/sd[non]),axis=1)
        critical_value=float(np.quantile(standardized,.95,method="higher"))
    else:critical_value=0.
    exact("critical_joint_draws",c["joint_valid_draws"],joint.sum())
    exact("critical_nonconstant",c["nonconstant"],non.sum())
    exact("critical_constant",c["constant"],constant.sum())
    close("critical_value",critical_value,c["critical_value"]);critical_checks+=4
    for i,key in enumerate(keys):
        t,h,head,rname=key;r=intervals[t,h,head,rname,L]
        assert r["primary"]==str(L==336).lower() or r["primary"]==str(L==336)
        exact("interval_n",r["n"],ns[i]);exact("interval_valid_draws",r["valid_draws"],valid[i])
        status="constant" if constant[i] else "resolved";assert r["status"]==status
        assert tuple(int(r[v]) for v in ("wins","ties","losses"))==signs[i]
        lo,hi=base[i]-critical_value*sd[i],base[i]+critical_value*sd[i]
        nominal=np.nanquantile(boot[:,i],[.025,.975],method="linear")
        for field,value in (("delta",base[i]),("bootstrap_sd",sd[i]),("nominal_lo",nominal[0]),("nominal_hi",nominal[1]),("adjusted_lo",lo),("adjusted_hi",hi)):
            close("interval_"+field,value,r[field]);interval_checks+=1
        upper[key].append(hi)
    interval_checks+=4
for i,key in enumerate(keys):
    r=classes[key];close("classification_delta",base[i],r["delta"])
    status="robust" if base[i]<0 and max(upper[key])<0 else "suggestive" if base[i]<0 else "no_observed_improvement"
    assert r["classification"]==status
    checks["classification"]+=1
with (out/"replay.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(["quantity","comparisons","max_abs_discrepancy"])
    for name in sorted(errors):w.writerow([name,checks[name],errors[name]])
with (out/"fingerprints.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(["artifact","sha256"])
    for name,path in (("panel",panel),("predictions",pred),("metrics",scored/"metrics.csv"),("reliability",scored/"reliability.csv"),("attribution",scored/"attribution.csv"),("intervals",scored/"intervals.csv"),("critical",scored/"critical.csv"),("classification",scored/"classification.csv")):w.writerow([name,digest(path)])
gate="PASS_DIRECTION_SCORE_REPLAY 72 720 168 120 360 30000 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
