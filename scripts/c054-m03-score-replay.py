"""C054 M03 independent statistical replay: direct-index multiplicity resampling."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import csv,datetime as dt,hashlib,itertools,math,pathlib,sys
from collections import defaultdict
import numpy as np

SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24,168)
HEADS=("point","direction","rv","quote","trades")
REC=("spot","basis","derivatives_activity","all_derivatives","sanity")
TRAIN=((31881,31806,31536,29472),(32217,32142,31872,29808))
START,DEV,END=1577836800,1704067200,1735689600
N=8784
DRAWS=10000
LENGTHS=(168,336,672)
EPS=1e-12
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[
    f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+[
    "future_return","future_rv","future_quote","future_trades","trade_spot_log_basis","mark_index_log_spread","mark_spot_log_spread","futures_quote_1","futures_trades_1"]
PRED=["symbol","horizon_hours","head","origin_epoch","recipe","transformed_prediction","prediction"]
SAN=["symbol","horizon_hours","head","origin_epoch","prediction"]
SCHEMAS={
 "metrics.csv":("symbol,horizon_hours,head,recipe,n,mean_loss",200,(5,)),
 "reliability.csv":("symbol,horizon_hours,recipe,bin,n,mean_probability,event_rate",400,(5,6)),
 "attribution.csv":("symbol,horizon_hours,head,recipe,n,delta_vs_sanity,relative_reduction_vs_sanity",160,(5,6)),
 "intervals.csv":("symbol,horizon_hours,head,recipe,block_hours,primary,n,valid_draws,delta,bootstrap_sd,nominal_lo,nominal_hi,adjusted_lo,adjusted_hi,wins,ties,losses",360,(8,9,10,11,12,13)),
 "critical.csv":("block_hours,joint_valid_draws,nonconstant,constant,critical_value,starts_sha256",3,(4,)),
 "classification.csv":("symbol,horizon_hours,head,recipe,n,delta,relative_reduction,classification",120,(5,6)),
 "selection.csv":("symbol,horizon_hours,head,recipe,mean_loss,classification,exploratory_horizon",40,(4,))
}

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read(f,fields):
    r=csv.reader(f);assert next(r)==fields
    return r

def val(s):
    v=float(s);assert math.isfinite(v);return v

def targets(path):
    result={};counts=defaultdict(int);prior=None
    with path.open(encoding="ascii",newline="") as f:
        for r in read(f,HEADER):
            assert len(r)==31
            sym,part=r[:2];h=int(r[2]);o=int(r[3])
            si=SYMS.index(sym);pi=("train","development").index(part);hi=HS.index(h)
            key=(si,pi,hi,o)
            assert prior is None or key>prior
            prior=key
            lo,cut=(1578441600,DEV) if pi==0 else (DEV,END)
            assert o%3600==0 and lo<=o and o-168*3600-300>=START and o+h*3600<cut
            date=dt.datetime.fromtimestamp(o,dt.timezone.utc)
            assert (int(r[4]),int(r[5]))==(date.hour,date.weekday())
            group=(sym,part,h);i=counts[group];counts[group]+=1
            if pi==0:continue
            assert o==DEV+3600*i
            ret,rv,q=map(val,r[22:25]);tr=int(r[25])
            assert rv>=0 and q>=0 and 0<=tr<2**64
            result.setdefault((sym,h),[]).append((ret,int(ret>0),rv,q,tr))
    for si,sym in enumerate(SYMS):
        for hi,h in enumerate(HS):
            assert counts[sym,"train",h]==TRAIN[si][hi]
            assert counts[sym,"development",h]==N-h
    assert len(counts)==16
    return {key:np.asarray(v,dtype=np.float64) for key,v in result.items()}

def loss(head,y,p):
    # Independent scalar residual calculation. Use NumPy scalar logarithms to
    # preserve exact floating sign/tie semantics of the locked formula.
    if head=="rv":
        assert p>=EPS and y>=0
        ratio=max(y,EPS)/p
        assert ratio>0
        v=ratio-np.log(ratio)-1
    elif head in ("quote","trades"):
        assert p>=0 and y>=0
        e=np.log1p(p)-np.log1p(y);v=e*e
    else:
        if head=="direction":assert 0<=p<=1 and y in (0.,1.)
        e=p-y;v=e*e
    assert math.isfinite(v)
    return float(v)

def relative(head,d,ref):
    return -d/ref if head!="rv" and ref>0 else ""

def mean(v):
    return math.fsum(v)/len(v)

def collect(panel,pred,sanity):
    y=targets(panel)
    output={k:[] for k in SCHEMAS}
    tasks=[];contrasts=[];series=[]
    with pred.open(encoding="ascii",newline="") as pf,sanity.open(encoding="ascii",newline="") as sf:
        p=read(pf,PRED);s=read(sf,SAN)
        for sym,h,head in itertools.product(SYMS,HS,HEADS):
            hi=HEADS.index(head);obs=y[sym,h][:,hi];n=len(obs)
            forecasts=[[] for _ in REC]
            for i in range(n):
                key=[sym,str(h),head,str(DEV+i*3600)]
                for j,recipe in enumerate(REC[:4]):
                    r=next(p);assert len(r)==7 and r[:5]==key+[recipe]
                    val(r[5]);forecasts[j].append(val(r[6]))
                r=next(s);assert len(r)==5 and r[:4]==key
                forecasts[4].append(val(r[4]))
            if head=="point":assert all(v==0 for v in forecasts[4])
            if head=="direction":assert len(set(forecasts[4]))==1
            vectors=[np.fromiter((loss(head,a,b) for a,b in zip(obs,pp)),dtype=np.float64,count=n) for pp in forecasts]
            means=[mean(v) for v in vectors]
            tasks.append(((sym,h,head),means))
            for j,recipe in enumerate(REC):
                output["metrics.csv"].append((sym,h,head,recipe,n,means[j]))
                if head=="direction":
                    bins=[[] for _ in range(10)]
                    for a,b in zip(obs,forecasts[j]):
                        bins[min(int(10*b),9)].append((b,a))
                    for k,items in enumerate(bins):
                        output["reliability.csv"].append((sym,h,recipe,k,len(items),mean([v[0] for v in items]) if items else "",mean([v[1] for v in items]) if items else ""))
                if j<4:
                    d=mean(vectors[j]-vectors[4])
                    output["attribution.csv"].append((sym,h,head,recipe,n,d,relative(head,d,means[4])))
                if 0<j<4:
                    v=vectors[j]-vectors[0]
                    constant=bool(np.all(v==v[0]))
                    d=float(v[0]) if constant else mean(v)
                    signs=tuple(sum(1 for a in v if op(a)) for op in (lambda a:a<0,lambda a:a==0,lambda a:a>0))
                    assert sum(signs)==n
                    contrasts.append(((sym,h,head,recipe),n,d,constant,signs,means[0]))
                    series.append(v)
        assert next(p,None) is None and next(s,None) is None
    assert len(tasks)==40 and len(contrasts)==120
    return output,tasks,contrasts,series

def resample(series,starts,length,n):
    # Independent direct index generation, then bincount multiplicities.
    # Bound memory by 64 draws, with one matrix product across all contrasts.
    widths=[min(length,n-i*length) for i in range(starts.shape[1])]
    assert sum(widths)==n and widths[-1]>0
    offsets=np.concatenate([np.arange(w,dtype=np.int64) for w in widths])
    which=np.repeat(np.arange(len(widths)),widths)
    support=np.array([len(s) for s in series])
    mat=np.zeros((n,len(series)),dtype=np.float64)
    for j,v in enumerate(series):mat[:len(v),j]=v
    # Only four unique support masks; no dense draw×time×contrast tensor.
    unique,inverse=np.unique(support,return_inverse=True)
    masks=(np.arange(n)[:,None]<unique[None,:]).astype(np.float64)
    samples=np.full((len(starts),len(series)),np.nan)
    for first in range(0,len(starts),64):
        ss=starts[first:first+64]
        idx=(ss[:,which]+offsets[None,:])%n
        weight=np.stack([np.bincount(row,minlength=n) for row in idx]).astype(np.float64)
        assert np.all(weight.sum(axis=1)==n)
        sums=weight@mat;counts=(weight@masks)[:,inverse]
        np.divide(sums,counts,out=samples[first:first+len(ss)],where=counts>0)
    return samples

def bounds(samples,center,constant,minimum):
    valid=np.isfinite(samples)
    count=valid.sum(axis=0)
    assert np.all(count>=minimum)
    non=np.flatnonzero(~constant)
    joint=np.flatnonzero(np.all(valid[:,non],axis=1))
    assert len(joint)>=minimum
    sd=np.zeros(len(center))
    nominal=np.zeros((2,len(center)))
    for j in range(len(center)):
        if constant[j]:
            nominal[:,j]=center[j]
        else:
            sd[j]=np.std(samples[joint,j],ddof=1)
            assert math.isfinite(sd[j]) and sd[j]>0
            nominal[:,j]=np.quantile(samples[valid[:,j],j],[.025,.975],method="linear")
    if len(non):
        z=np.abs((samples[np.ix_(joint,non)]-center[non])/sd[non])
        c=float(np.quantile(z.max(axis=1),.95,method="higher"))
    else:c=0.
    adj=np.array([center-c*sd,center+c*sd])
    return count,len(joint),sd,nominal,adj,c

def inference(out,tasks,contrasts,series):
    center=np.array([r[2] for r in contrasts])
    const=np.array([r[3] for r in contrasts])
    by_length=[]
    for length in LENGTHS:
        starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(DRAWS,math.ceil(N/length)),dtype=np.int64)
        h=hashlib.sha256(starts.astype("<i8",copy=False).tobytes()).hexdigest()
        samples=resample(series,starts,length,N)
        count,joint,sd,nom,adj,c=bounds(samples,center,const,9500)
        out["critical.csv"].append((length,joint,int((~const).sum()),int(const.sum()),c,h))
        by_length.append((count,sd,nom,adj))
    statuses=[]
    for j,(key,n,d,constant,signs,ref) in enumerate(contrasts):
        upper=[]
        for length,(count,sd,nom,adj) in zip(LENGTHS,by_length):
            upper.append(adj[1,j])
            out["intervals.csv"].append((*key,length,int(length==336),n,int(count[j]),d,sd[j],nom[0,j],nom[1,j],adj[0,j],adj[1,j],*signs))
        status="no_observed_improvement"
        if d<0:status="robust" if max(upper)<0 else "suggestive"
        statuses.append(status)
        out["classification.csv"].append((*key,n,d,relative(key[2],d,ref),status))
    for i,(key,means) in enumerate(tasks):
        robust=[j for j in range(1,4) if statuses[3*i+j-1]=="robust"]
        chosen=sorted(robust,key=lambda j:(means[j],j))[0] if robust else 0
        out["selection.csv"].append((*key,REC[chosen],means[chosen],"robust" if robust else "retained_reference",int(key[1]==168)))

def selftest():
    s=[np.array([1.,2.,3.,4.]),np.zeros(4),np.full(4,5.)]
    starts=np.array([[4,1],[0,3],[3,4],[1,2]],dtype=np.int64)
    actual=resample(s,starts,3,5)
    for a,ss in zip(actual,starts):
        idx=[(ss[0]+k)%5 for k in range(3)]+[(ss[1]+k)%5 for k in range(2)]
        expected=[mean([v[k] for k in idx if k<len(v)]) for v in s]
        assert np.array_equal(a,expected)
    _,j,sd,nom,adj,c=bounds(actual,np.array([2.5,0.,5.]),np.array([False,True,True]),4)
    assert j==4 and sd[0]>0 and np.array_equal(adj[:,1:],[[0.,5.],[0.,5.]])
    assert loss("direction",0.,0.)==0 and loss("point",1.,2.)==1
    assert loss("rv",EPS,EPS)==0 and loss("quote",0.,0.)==0
    print("PASS_C054_SCORE_REPLAY_SYNTHETIC")

def main():
    panel,pred,sanity,primary,out=map(pathlib.Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    assert digest(panel)=="cb6a6795a9d44d1e7a4d433932bbe7a626f127c824f2615cac4d26041537949d"
    paths={"matched.csv":panel,"forecasts.csv":pred,"sanity.csv":sanity}
    paths.update({name:primary/name for name in SCHEMAS})
    with (primary/"fingerprints.csv").open(encoding="ascii",newline="") as f:
        rows=list(read(f,["artifact","sha256"]))
    assert len(rows)==len(paths) and len({r[0] for r in rows})==len(paths)
    assert dict(rows)=={name:digest(p) for name,p in paths.items()}
    expected,tasks,contrasts,series=collect(panel,pred,sanity)
    inference(expected,tasks,contrasts,series)
    checks=defaultdict(lambda:[0,0.])
    for name,(header,n,floats) in SCHEMAS.items():
        fields=header.split(",");ref=expected[name]
        assert len(ref)==n
        with (primary/name).open(encoding="ascii",newline="") as f:
            rr=read(f,fields)
            for want in ref:
                got=next(rr);assert len(got)==len(want)==len(fields)
                for j,(a,b) in enumerate(zip(got,want)):
                    key=f"{name}:{fields[j]}"
                    error=0.
                    if j in floats and b!="":
                        v=val(a);error=abs(v-b)
                        assert error<=1e-10+1e-8*abs(b),(key,v,b,error)
                    else:assert a==str(b),(key,a,b)
                    checks[key][0]+=1;checks[key][1]=max(checks[key][1],error)
            assert next(rr,None) is None
    with (out/"replay.csv").open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("quantity","comparison_count","max_abs_discrepancy"))
        w.writerows((k,n,format(d,".17e")) for k,(n,d) in sorted(checks.items()))
    with (out/"fingerprints.csv").open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("artifact","sha256"));w.writerows((name,digest(p)) for name,p in paths.items())
    print("PASS_C054_SCORE_REPLAY 200 400 160 120 360 40 30000 zero assessment")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()
