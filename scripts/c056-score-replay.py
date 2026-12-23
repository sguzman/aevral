"""Independent C056 scalar-loss and direct-index bootstrap replay."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):os.environ[k]="1"
import csv,hashlib,itertools,math,pathlib,sys
import numpy as np
ASSETS=("BTCUSDT","ETHUSDT")
H=(1,6,24)
T=("rv","quote","trades")
R=("prior_reference","raw_ridge","dct_ridge","haar_ridge","raw_dct_ridge","raw_haar_ridge")
N=8784
START=1704067200
PIN="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
SCHEMA={
"metrics.csv":("symbol,horizon_hours,target,recipe,n,mean_loss",108,(5,)),
"contrasts.csv":("symbol,horizon_hours,target,candidate,reference,n,delta,classification",162,(6,)),
"intervals.csv":("symbol,horizon_hours,target,candidate,reference,block_hours,n,valid_draws,delta,sd,nominal_lo,nominal_hi,adjusted_lo,adjusted_hi,wins,ties,losses",486,(8,9,10,11,12,13)),
"critical.csv":("block_hours,joint_valid_draws,nonconstant,constant,critical_value,starts_sha256",3,(4,)),
"selection.csv":("symbol,horizon_hours,target,recipe,mean_loss,classification",18,(4,))}
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def loss(t,y,p):
    assert math.isfinite(y) and math.isfinite(p) and y>=0 and p>=0
    if t=="rv":
        assert p>=1e-12
        r=max(y,1e-12)/p
        return float(r-np.log(r)-1)
    d=np.log1p(p)-np.log1p(y)
    return float(d*d)
def avg(v):return math.fsum(v)/len(v)
def collect(natural,forecasts):
    assert sha(natural)==PIN
    labels={}
    with open(natural,encoding="ascii",newline="") as f:
        r=csv.reader(f);next(r)
        for a in r:
            if a[1]=="development" and int(a[2]) in H:
                k=a[0],int(a[2]),int(a[3]);assert k not in labels
                labels[k]=(float(a[23]),float(a[24]),int(a[25]))
    metrics=[];tasks=[];contrasts=[];series=[]
    with open(forecasts,encoding="ascii",newline="") as f:
        reader=csv.reader(f)
        assert next(reader)==["symbol","horizon_hours","target","origin_epoch","recipe","transformed_prediction","prediction"]
        groups=itertools.groupby(reader,lambda a:(a[0],int(a[1]),a[2]))
        for (s,h,t),(key,group) in zip(itertools.product(ASSETS,H,T),groups):
            assert key==(s,h,t)
            origins=[];losses=[]
            for o,rg in itertools.groupby(group,lambda a:int(a[3])):
                assert not origins or o>origins[-1]
                assert START<=o<START+3600*N and (o-START)%3600==0
                vals=list(rg);assert len(vals)==6
                y=labels[s,h,o][T.index(t)]
                row=[]
                for j,a in enumerate(vals):
                    assert a[:5]==[s,str(h),t,str(o),R[j]]
                    assert (a[5]=="" if j==0 else math.isfinite(float(a[5])))
                    row.append(loss(t,y,float(a[6])))
                origins.append(o);losses.append(row)
            assert origins
            z=np.array(losses);means=[avg(z[:,j]) for j in range(6)]
            tasks.append(((s,h,t),means))
            for j,recipe in enumerate(R):metrics.append((s,h,t,recipe,len(z),means[j]))
            for j,k in [(j,0) for j in range(1,6)]+[(j,1) for j in range(2,6)]:
                v=z[:,j]-z[:,k];constant=bool(np.all(v==v[0]))
                d=float(v[0]) if constant else avg(v)
                signs=tuple(sum(1 for x in v if fn(x)) for fn in (lambda x:x<0,lambda x:x==0,lambda x:x>0))
                contrasts.append(((s,h,t,R[j],R[k]),len(v),d,constant,signs))
                a=np.full(N,np.nan);a[(np.array(origins)-START)//3600]=v;series.append(a)
        assert next(groups,None) is None
    assert len(tasks)==18 and len(contrasts)==162
    return metrics,tasks,contrasts,series
def resample(series,starts,width,n):
    widths=[min(width,n-i*width) for i in range(starts.shape[1])]
    assert sum(widths)==n
    offsets=np.concatenate([np.arange(w,dtype=np.int64) for w in widths])
    which=np.repeat(np.arange(len(widths)),widths)
    a=np.array(series).T;mask=np.isfinite(a).astype(float);a=np.nan_to_num(a)
    unique,inv=np.unique(mask.T,axis=0,return_inverse=True)
    samples=np.full((len(starts),len(series)),np.nan)
    for start in range(0,len(starts),64):
        ss=starts[start:start+64]
        indices=(ss[:,which]+offsets)%n
        weights=np.stack([np.bincount(row,minlength=n) for row in indices]).astype(float)
        assert np.all(weights.sum(axis=1)==n)
        sums=weights@a;counts=(weights@unique.T)[:,inv]
        np.divide(sums,counts,out=samples[start:start+len(ss)],where=counts>0)
    return samples
def bounds(samples,center,constant):
    valid=np.isfinite(samples);count=valid.sum(axis=0);joint=np.flatnonzero(valid.all(axis=1))
    assert np.all(count>=9500) and len(joint)>=9500
    sd=np.zeros(len(center));nom=np.zeros((2,len(center)))
    for j in range(len(center)):
        if constant[j]:nom[:,j]=center[j]
        else:
            sd[j]=np.std(samples[joint,j],ddof=1);assert sd[j]>0
            nom[:,j]=np.quantile(samples[valid[:,j],j],[.025,.975],method="linear")
    non=np.flatnonzero(~constant)
    if len(non):
        z=np.abs((samples[np.ix_(joint,non)]-center[non])/sd[non])
        c=float(np.quantile(z.max(axis=1),.95,method="higher"))
    else:c=0.
    return count,len(joint),sd,nom,np.array([center-c*sd,center+c*sd]),c
def compute(natural,forecasts):
    metrics,tasks,contrasts,series=collect(natural,forecasts)
    center=np.array([x[2] for x in contrasts]);constant=np.array([x[3] for x in contrasts])
    results={};crit=[];interval=[];classes=[];by=[]
    for width in (168,336,672):
        starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(10000,math.ceil(N/width)),dtype=np.int64)
        digest=hashlib.sha256(starts.astype("<i8",copy=False).tobytes()).hexdigest()
        count,joint,sd,nom,adj,c=bounds(resample(series,starts,width,N),center,constant)
        crit.append((width,joint,int((~constant).sum()),int(constant.sum()),c,digest))
        by.append((count,sd,nom,adj))
    statuses=[]
    for j,(key,n,d,constant,signs) in enumerate(contrasts):
        uppers=[]
        for width,(count,sd,nom,adj) in zip((168,336,672),by):
            uppers.append(adj[1,j])
            interval.append((*key,width,n,int(count[j]),d,sd[j],nom[0,j],nom[1,j],adj[0,j],adj[1,j],*signs))
        status="robust" if d<0 and max(uppers)<0 else "suggestive" if d<0 else "no_observed_improvement"
        classes.append((*key,n,d,status));statuses.append(status)
    selection=[]
    for i,(key,means) in enumerate(tasks):
        eligible=[j for j in range(1,6) if statuses[9*i+j-1]=="robust"]
        k=sorted(eligible,key=lambda j:(means[j],j))[0] if eligible else 0
        selection.append((*key,R[k],means[k],"robust" if eligible else "retained_reference"))
    return dict(zip(SCHEMA,(metrics,classes,interval,crit,selection)))
def main():
    natural,forecasts,primary,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
    paths={"natural.csv":natural,"forecasts.csv":forecasts,**{k:primary/k for k in SCHEMA}}
    with open(primary/"fingerprints.csv",newline="") as f:
        r=csv.reader(f);assert next(r)==["artifact","sha256"];pins=list(r)
    assert len(pins)==len(paths) and dict(pins)=={k:sha(v) for k,v in paths.items()}
    expected=compute(natural,forecasts);checks=[]
    for name,(header,n,floats) in SCHEMA.items():
        rows=expected[name];assert len(rows)==n;maximum=0.
        with open(primary/name,encoding="ascii",newline="") as f:
            r=csv.reader(f);assert next(r)==header.split(",")
            for a,b in zip(r,rows):
                assert len(a)==len(b)==len(header.split(","))
                for j,(x,y) in enumerate(zip(a,b)):
                    if j in floats:
                        e=abs(float(x)-y);assert math.isfinite(e) and e<=1e-10+1e-8*abs(y),(name,j,e)
                        maximum=max(maximum,e)
                    else:assert x==str(y),(name,j,x,y)
            assert next(r,None) is None
        checks.append((name,n,format(maximum,".17e")))
    with open(out/"replay.csv","w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("artifact","rows","max_abs_discrepancy"));w.writerows(checks)
    with open(out/"fingerprints.csv","w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(("artifact","sha256"));w.writerows((k,sha(v)) for k,v in paths.items())
    print("PASS_C056_SCORE_REPLAY 108 162 486 18 30000 zero assessment")
def selftest():
    assert loss("rv",1.,1.)==0 and loss("quote",0.,0.)==0
    a=[np.array([1.,2.,np.nan,4.,5.]),np.zeros(5)]
    starts=np.array([[4,0],[1,3]],dtype=np.int64)
    z=resample(a,starts,3,5)
    for i,ss in enumerate(starts):
        ix=[(ss[0]+k)%5 for k in range(3)]+[(ss[1]+k)%5 for k in range(2)]
        assert z[i,0]==np.nanmean(a[0][ix]) and z[i,1]==0
    print("PASS_C056_SCORE_REPLAY_SYNTHETIC")
if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()
