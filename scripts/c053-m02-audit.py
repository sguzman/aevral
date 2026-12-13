"""C053 independent scalar rare-event score and direct-index bootstrap audit."""
import collections,csv,datetime,hashlib,math,pathlib,sys
import numpy as np
targets,thresholds,pred,scored,out=map(pathlib.Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
N=8784;START=1704067200;DRAWS=10000
HS=(1,6,24,168);SYMS=("BTCUSDT","ETHUSDT")
EVENT=("lower_return","upper_return","drawdown","large_move")
RS=("empirical_static","calendar_rate","empirical_persistence","empirical_multiscale","ridge_event")
TRAIN_N=(32289,32214,31944,29880)
TASKS=[(s,h,e) for s in SYMS for h in HS for e in EVENT]
CONTRASTS=[(*k,r) for k in TASKS for r in RS[1:]]
CNUM=len(CONTRASTS)
assert CNUM==128 and np.__version__=="2.3.5"
checks=collections.Counter();errors=collections.defaultdict(float)
def close(name,a,b):
    a,b=float(a),float(b);e=abs(a-b)
    assert math.isfinite(a) and math.isfinite(b) and e<=1e-10+1e-8*abs(b),(name,a,b)
    checks[name]+=1;errors[name]=max(errors[name],e)
def exact(name,a,b):
    assert int(a)==int(b),(name,a,b)
    checks[name]+=1;errors[name]=max(errors[name],0.)
def avg(v):return math.fsum(v)/len(v)
def squared_residual(p,y):
    d=p-y
    return d*d
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def task(r):return (r["symbol"],int(r["horizon_hours"]),r["event"])
def load_csv(name,key,expected):
    with (scored/name).open(newline="") as f:rows=list(csv.DictReader(f))
    keys=[key(r) for r in rows]
    assert keys==expected and len(set(keys))==len(keys),(name,len(keys),len(expected))
    return dict(zip(keys,rows))
model_keys=[(*k,r) for k in TASKS for r in RS]
metrics=load_csv("metrics.csv",lambda r:(*task(r),r["recipe"]),model_keys)
reliability=load_csv("reliability.csv",lambda r:(*task(r),r["recipe"],int(r["bin"])),[(*k,b) for k in model_keys for b in range(10)])
concentration=load_csv("concentration.csv",task,TASKS)
months=load_csv("months.csv",lambda r:(*task(r),int(r["month"])),[(*k,m) for k in TASKS for m in range(1,13)])
attribution=load_csv("attribution.csv",lambda r:(*task(r),r["candidate"],r["reference"]),[(*k,RS[3],RS[2]) for k in TASKS])
intervals=load_csv("intervals.csv",lambda r:(*task(r),r["recipe"],int(r["block_hours"])),[(*k,L) for L in (168,336,672) for k in CONTRASTS])
critical=load_csv("critical.csv",lambda r:int(r["block_hours"]),[168,336,672])
classes=load_csv("classification.csv",lambda r:(*task(r),r["recipe"]),CONTRASTS)
actual={}
with targets.open(newline="") as f:
    it=csv.DictReader(f)
    assert it.fieldnames==["symbol","partition","horizon_hours","origin_epoch","future_return","future_drawdown","future_large_move"]
    last=None
    for r in it:
        if r["partition"]=="train":continue
        assert r["partition"]=="development"
        s,h,o=r["symbol"],int(r["horizon_hours"]),int(r["origin_epoch"])
        assert s in SYMS and h in HS
        k=(SYMS.index(s),HS.index(h),o)
        assert last is None or k>last;last=k
        i=(o-START)//3600
        assert (o-START)%3600==0 and 0<=i<N-h
        y=tuple(float(r[v]) for v in ("future_return","future_drawdown","future_large_move"))
        assert all(map(math.isfinite,y)) and min(y[1:])>=0
        assert (s,h,o) not in actual
        actual[s,h,o]=y
assert len(actual)==69874
frozen={}
with thresholds.open(newline="") as f:
    it=csv.DictReader(f)
    assert it.fieldnames==["symbol","horizon_hours","event","train_n","rank","threshold","location","event_n","tie_n","rate"]
    for key in TASKS:
        r=next(it);assert task(r)==key
        s,h,e=key;n=int(r["train_n"]);c=int(r["event_n"]);t=int(r["tie_n"]);q=float(r["threshold"]);mu=float(r["location"]);rate=float(r["rate"])
        assert n==TRAIN_N[HS.index(h)] and int(r["rank"])==(n*(5 if e==EVENT[0] else 95)+99)//100-1
        assert 0<c<n and 0<t<=n-c and rate==c/n and all(map(math.isfinite,(q,mu,rate)))
        frozen[key]=(q,n,c,rate)
    assert next(it,None) is None
delta=np.zeros((N,CNUM),dtype=float);base=[];ns=[];signs=[];keys=[];deg={}
total=0
with pred.open(newline="") as f:
    it=csv.DictReader(f)
    assert it.fieldnames==["symbol","horizon_hours","event","origin_epoch","recipe","probability","event_count"]
    for key in TASKS:
        s,h,e=key;n=N-h;q,tn,tne,rate=frozen[key]
        values=[actual[s,h,START+3600*i][0 if e in EVENT[:2] else EVENT.index(e)-1] for i in range(n)]
        events=[v<q if e==EVENT[0] else v>q for v in values]
        ties=[v==q for v in values];ne=sum(events);nt=sum(ties);er=ne/n
        deg[key]=ne in (0,n)
        c=concentration[key]
        for name,v in (("n",n),("event_n",ne),("tie_n",nt),("occupied_168h_blocks",len({i//168 for i,v in enumerate(events) if v})),("eligible_168h_blocks",len({i//168 for i in range(n)}))):
            exact("concentration_"+name,c[name],v)
        month=collections.defaultdict(list)
        for i in range(n):month[datetime.datetime.fromtimestamp(START+3600*i,datetime.timezone.utc).month].append(i)
        for m in range(1,13):
            ix=month[m];r=months[(*key,m)]
            exact("month_n",r["n"],len(ix));exact("month_event_n",r["event_n"],sum(events[i] for i in ix));exact("month_tie_n",r["tie_n"],sum(ties[i] for i in ix))
        pp=[[] for _ in RS]
        for i in range(n):
            for j,rname in enumerate(RS):
                r=next(it);assert task(r)==key and int(r["origin_epoch"])==START+3600*i and r["recipe"]==rname
                p=float(r["probability"]);assert math.isfinite(p) and 0<=p<=1
                if j in (0,2,3):
                    c=int(r["event_count"]);assert 0<=c<=tn and p==c/tn
                    if j==0:assert c==tne and p==rate
                else:assert r["event_count"]==""
                pp[j].append(p);total+=1
        losses=[[squared_residual(p,float(y)) for p,y in zip(v,events)] for v in pp]
        briers=[avg(v) for v in losses]
        for j,rname in enumerate(RS):
            r=metrics[(*key,rname)];mp=avg(pp[j])
            for name,v in (("n",n),("event_n",ne),("non_event_n",n-ne),("tie_n",nt)):exact("metric_"+name,r[name],v)
            assert r["degenerate"]==str(deg[key])
            for name,v in (("event_rate",er),("mean_probability",mp),("calibration_bias",mp-er),("brier",briers[j])):close("metric_"+name,v,r[name])
            if briers[0]>0:close("relative_brier_reduction",(briers[0]-briers[j])/briers[0],r["relative_brier_reduction"])
            else:assert r["relative_brier_reduction"]==""
            bins=[[] for _ in range(10)]
            for i,p in enumerate(pp[j]):bins[min(int(10*p),9)].append(i)
            for b,ix in enumerate(bins):
                rr=reliability[(*key,rname,b)];exact("reliability_n",rr["n"],len(ix))
                if ix:
                    close("reliability_probability",avg([pp[j][i] for i in ix]),rr["mean_probability"])
                    close("reliability_event_rate",sum(events[i] for i in ix)/len(ix),rr["event_rate"])
                else:assert rr["mean_probability"]==rr["event_rate"]==""
        r=attribution[(*key,RS[3],RS[2])];exact("attribution_n",r["n"],n)
        close("attribution_delta",avg([a-b for a,b in zip(losses[3],losses[2])]),r["delta"])
        for j,rname in enumerate(RS[1:],1):
            k=(*key,rname);idx=len(keys);assert CONTRASTS[idx]==k
            d=[a-b for a,b in zip(losses[j],losses[0])]
            delta[:n,idx]=d;keys.append(k);base.append(avg(d));ns.append(n)
            signs.append((sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d)))
    assert next(it,None) is None
assert total==1397480 and len(keys)==128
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
        s,h,event,rname=key;r=intervals[s,h,event,rname,L]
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
    assert r["classification"]==status and r["degenerate"]==str(deg[key[:3]])
    checks["classification"]+=1
with (out/"replay.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(["quantity","comparisons","max_abs_discrepancy"])
    for name in sorted(checks):w.writerow([name,checks[name],errors[name]])
with (out/"fingerprints.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n");w.writerow(["artifact","sha256"])
    for name,path in (("targets",targets),("thresholds",thresholds),("forecasts",pred)):w.writerow([name,digest(path)])
    for name in ("metrics","reliability","concentration","months","attribution","intervals","critical","classification"):w.writerow([name,digest(scored/(name+".csv"))])
gate="PASS_TAIL_SCORE_REPLAY 160 1600 32 384 32 128 384 30000 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
