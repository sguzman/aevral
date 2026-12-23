"""C056 paired scoring on the frozen retained development keys."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):os.environ[k]="1"
import csv,hashlib,itertools,math,pathlib,sys
import numpy as np
SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24)
TS=("rv","quote","trades")
REC=("prior_reference","raw_ridge","dct_ridge","haar_ridge","raw_dct_ridge","raw_haar_ridge")
N=8784
DEV=1704067200
LENGTHS=(168,336,672)
PIN="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
HEADERS={
"metrics.csv":"symbol,horizon_hours,target,recipe,n,mean_loss",
"contrasts.csv":"symbol,horizon_hours,target,candidate,reference,n,delta,classification",
"intervals.csv":"symbol,horizon_hours,target,candidate,reference,block_hours,n,valid_draws,delta,sd,nominal_lo,nominal_hi,adjusted_lo,adjusted_hi,wins,ties,losses",
"critical.csv":"block_hours,joint_valid_draws,nonconstant,constant,critical_value,starts_sha256",
"selection.csv":"symbol,horizon_hours,target,recipe,mean_loss,classification"}
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,header,rows):
    with open(p,"w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header.split(","))
        for row in rows:w.writerow([format(v,".17e") if isinstance(v,(float,np.floating)) else v for v in row])
def losses(t,y,p):
    assert np.isfinite(y).all() and np.isfinite(p).all() and (p>=0).all()
    if t=="rv":
        assert (p>=1e-12).all()
        r=np.maximum(y[:,None],1e-12)/p;z=r-np.log(r)-1
    else:
        r=np.log1p(p)-np.log1p(y[:,None]);z=r*r
    assert np.isfinite(z).all();return z
def labels(path):
    assert sha(path)==PIN
    out={}
    with open(path,encoding="ascii",newline="") as f:
        r=csv.reader(f);next(r)
        for a in r:
            if a[1]!="development" or int(a[2]) not in HS:continue
            key=a[0],int(a[2]),int(a[3])
            assert key not in out
            out[key]=[float(a[23]),float(a[24]),int(a[25])]
    return out
def collect(panel,forecast):
    yy=labels(panel);metrics=[];tasks=[];keys=[];vecs=[];signs=[];refs=[]
    with open(forecast,encoding="ascii",newline="") as f:
        r=csv.reader(f);assert next(r)==["symbol","horizon_hours","target","origin_epoch","recipe","transformed_prediction","prediction"]
        for s,h,t in itertools.product(SYMS,HS,TS):
            origins=[];p=[];last=-1
            while True:
                if 'pending' not in locals():pending=next(r,None)
                if pending is None or pending[:3]!=[s,str(h),t]:break
                o=int(pending[3]);assert o>last and DEV<=o<DEV+N*3600 and (o-DEV)%3600==0;last=o
                row=[]
                for j,recipe in enumerate(REC):
                    a=pending if j==0 else next(r)
                    assert a[:5]==[s,str(h),t,str(o),recipe] and (a[5]=="" if j==0 else math.isfinite(float(a[5])))
                    row.append(float(a[6]))
                origins.append(o);p.append(row);pending=next(r,None)
            assert origins
            y=np.array([yy[s,h,o][TS.index(t)] for o in origins])
            z=losses(t,y,np.array(p));means=z.mean(axis=0)
            tasks.append(((s,h,t),means))
            for j,recipe in enumerate(REC):metrics.append((s,h,t,recipe,len(y),means[j]))
            for j,k in [(j,0) for j in range(1,6)]+[(j,1) for j in range(2,6)]:
                v=z[:,j]-z[:,k];keys.append((s,h,t,REC[j],REC[k]))
                arr=np.full(N,np.nan);idx=(np.array(origins)-DEV)//3600;arr[idx]=v;vecs.append(arr)
                signs.append((int((v<0).sum()),int((v==0).sum()),int((v>0).sum())))
                refs.append(float(v[0] if np.all(v==v[0]) else v.mean()))
        assert pending is None and next(r,None) is None
    assert len(keys)==162
    return metrics,tasks,keys,np.array(vecs).T,signs,np.array(refs)
def prefix(x):
    z=np.concatenate((x,x),axis=0)
    return np.vstack((np.zeros((1,x.shape[1])),np.cumsum(z,axis=0)))
def infer(samples,center,constant):
    valid=np.isfinite(samples);count=valid.sum(axis=0);joint=valid[:,~constant].all(axis=1)
    assert np.all(count>=9500) and joint.sum()>=9500
    sd=np.zeros(len(center));sd[~constant]=samples[joint][:,~constant].std(axis=0,ddof=1)
    assert np.all(sd[~constant]>0)
    c=float(np.quantile(np.max(np.abs((samples[joint][:,~constant]-center[~constant])/sd[~constant]),axis=1),.95,method="higher")) if (~constant).any() else 0.
    nom=np.nanquantile(samples,[.025,.975],axis=0,method="linear")
    nom[:,constant]=center[constant]
    return count,int(joint.sum()),sd,nom,np.array([center-c*sd,center+c*sd]),c
def main(panel,forecast,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    metrics,tasks,keys,delta,signs,center=collect(panel,forecast)
    mask=np.isfinite(delta);constant=np.array([np.all(v==v[0]) for v in (delta[:,j][mask[:,j]] for j in range(len(keys)))])
    dp=prefix(np.where(mask,delta,0.));mp=prefix(mask.astype(float))
    results=[];critical=[]
    for length in LENGTHS:
        starts=np.random.Generator(np.random.PCG64(20261212)).integers(0,N,size=(10000,math.ceil(N/length)),dtype=np.int64)
        digest=hashlib.sha256(starts.astype("<i8",copy=False).tobytes()).hexdigest()
        widths=np.minimum(length,N-length*np.arange(starts.shape[1]));assert widths.sum()==N
        samples=np.full((10000,len(keys)),np.nan)
        for i in range(0,10000,64):
            a=starts[i:i+64];z=a+widths
            num=(dp[z]-dp[a]).sum(axis=1);den=(mp[z]-mp[a]).sum(axis=1)
            np.divide(num,den,out=samples[i:i+len(a)],where=den>0)
        count,joint,sd,nom,adj,c=infer(samples,center,constant)
        critical.append((length,joint,int((~constant).sum()),int(constant.sum()),c,digest))
        results.append((count,sd,nom,adj))
    intervals=[];contrasts=[];statuses=[]
    for j,key in enumerate(keys):
        n=sum(signs[j]);d=center[j];upper=[]
        for length,(count,sd,nom,adj) in zip(LENGTHS,results):
            intervals.append((*key,length,n,int(count[j]),d,sd[j],nom[0,j],nom[1,j],adj[0,j],adj[1,j],*signs[j]));upper.append(adj[1,j])
        status="robust" if d<0 and max(upper)<0 else ("suggestive" if d<0 else "no_observed_improvement")
        contrasts.append((*key,n,d,status));statuses.append(status)
    selection=[]
    for i,(key,means) in enumerate(tasks):
        good=[j for j in range(1,6) if statuses[9*i+j-1]=="robust"]
        k=min(good,key=lambda j:(means[j],j)) if good else 0
        selection.append((*key,REC[k],means[k],"robust" if good else "retained_reference"))
    for name,rows in zip(HEADERS,(metrics,contrasts,intervals,critical,selection)):
        write(out/name,HEADERS[name],rows)
    write(out/"fingerprints.csv","artifact,sha256",[(n,sha(p)) for n,p in [("natural.csv",panel),("forecasts.csv",forecast)]+[(n,out/n) for n in HEADERS]])
    print("PASS_C056_SCORE 108 162 486 18 30000 zero assessment")
def selftest():
    z=losses("rv",np.array([1.,2.]),np.array([[1.,2.],[2.,2.]]));assert z[0,0]==z[1,0]==0
    assert losses("quote",np.array([0.]),np.array([[0.]]))[0,0]==0
    a=np.array([[1.,2.],[3.,4.],[5.,6.]])
    p=prefix(a);assert np.array_equal(p[5]-p[2],a[[2,0,1]].sum(axis=0))
    print("PASS_C056_SCORE_SYNTHETIC")
if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main(*sys.argv[1:])
