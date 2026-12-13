"""C055 primary architecture scoring: paired losses and doubled-prefix calendar bootstrap."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import csv,hashlib,math,pathlib,sys
import numpy as np

SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24,168)
HEADS=("rv","quote","trades")
RECIPES=("prior_reference","joint_ridge","random_feature_ridge","single_mlp","joint_mlp")
TRAIN=(32289,32214,31944,29880)
START,DEV,END=1577836800,1704067200,1735689600
N=8784
DRAWS=10000
LENGTHS=(168,336,672)
SEED=20261212
EPS=1e-12
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[
    f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+[
    "future_return","future_rv","future_quote","future_trades"]
PRED=["symbol","horizon_hours","target","origin_epoch","recipe","normalized_prediction","prediction"]

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def reader(f,header):
    r=csv.reader(f)
    assert next(r)==header
    return r

def finite(s):
    v=float(s)
    assert math.isfinite(v)
    return v

def nonneg(s):
    v=finite(s)
    assert v>=0
    return v

def integer(s):
    v=int(s)
    assert 0<=v<2**64
    return v

def labels(path):
    result={};joint={}
    with path.open(encoding="ascii",newline="") as f:
        rr=reader(f,HEADER)
        for si,sym in enumerate(SYMS):
            for part in ("train","development"):
                for hi,h in enumerate(HS):
                    n=TRAIN[hi] if part=="train" else N-h
                    previous=-1;origins=[]
                    y=np.empty((n,3)) if part=="development" else None
                    for i in range(n):
                        r=next(rr);assert len(r)==26 and r[:3]==[sym,part,str(h)]
                        o=int(r[3]);lo,cutoff=(1578441600,DEV) if part=="train" else (DEV,END)
                        assert o%3600==0 and lo<=o and o>previous and o-168*3600-300>=START and o+h*3600<cutoff
                        assert (int(r[4]),int(r[5]))==(o//3600%24,(o//86400+3)%7)
                        previous=o;origins.append(o)
                        if part=="development":
                            assert o==DEV+3600*i
                            y[i]=nonneg(r[23]),nonneg(r[24]),integer(r[25])
                    if si==0:joint[part,h]=origins
                    else:assert origins==joint[part,h]
                    if part=="development":result[sym,h]=y
        assert next(rr,None) is None
    return result

def check_domain(head,p):
    assert head in HEADS and math.isfinite(p)
    assert p>=(EPS if head=="rv" else 0)

def losses(head,y,p):
    assert head in HEADS and np.isfinite(y).all() and np.isfinite(p).all()
    if head=="rv":
        r=np.maximum(y[:,None],EPS)/p
        assert (r>0).all()
        out=r-np.log(r)-1
    else:
        r=np.log1p(p)-np.log1p(y[:,None])
        out=r*r
    assert np.isfinite(out).all()
    return out

def relative(head,delta,reference):
    return -delta/reference if head!="rv" and reference>0 else ""

def collect(panel,forecast):
    yy=labels(panel)
    metrics=[];attribution=[];tasks=[];contrasts=[]
    delta=np.zeros((N,72));mask=np.zeros((N,72),dtype=np.int64)
    const=[];means=[];signs=[]
    with forecast.open(encoding="ascii",newline="") as pf:
        pr=reader(pf,PRED)
        for sym in SYMS:
            for h in HS[:3]:
                n=N-h
                for hi,head in enumerate(HEADS):
                    key=(sym,h,head)
                    p=np.empty((n,5))
                    for i in range(n):
                        o=DEV+3600*i;prefix=[sym,str(h),head,str(o)]
                        for j,recipe in enumerate(RECIPES):
                            r=next(pr)
                            assert len(r)==7 and r[:5]==prefix+[recipe]
                            if j==0:assert r[5]==""
                            else:finite(r[5])
                            p[i,j]=finite(r[6]);check_domain(head,p[i,j])
                    ls=losses(head,yy[sym,h][:,hi],p)
                    mean=ls.mean(axis=0)
                    tasks.append((key,n,mean))
                    for j,recipe in enumerate(RECIPES):
                        metrics.append((*key,recipe,n,mean[j]))
                    for j,r in ((2,1),(3,1),(4,3)):
                        attribution.append((*key,RECIPES[j],RECIPES[r],n,float((ls[:,j]-ls[:,r]).mean())))
                    for j in range(1,5):
                        k=len(contrasts);v=ls[:,j]-ls[:,0]
                        delta[:n,k]=v;mask[:n,k]=1
                        contrasts.append((*key,RECIPES[j],n,mean[0]))
                        is_const=bool(np.all(v==v[0]))
                        const.append(is_const);means.append(float(v[0] if is_const else v.mean()))
                        signs.append((int((v<0).sum()),int((v==0).sum()),int((v>0).sum())))
        assert next(pr,None) is None
    assert (len(metrics),len(attribution),len(tasks),len(contrasts))==(90,54,18,72)
    return metrics,attribution,tasks,contrasts,delta,mask,np.array(const),np.array(means),signs

def prefix(x):
    return np.concatenate((np.zeros((1,x.shape[1]),dtype=x.dtype),np.cumsum(np.concatenate((x,x),axis=0),axis=0)),axis=0)

def block_means(delta,mask,starts,length):
    n,c=delta.shape
    widths=np.minimum(length,n-length*np.arange(starts.shape[1],dtype=np.int64))
    assert widths[-1]>0 and int(widths.sum())==n
    dp,mp=prefix(delta),prefix(mask)
    out=np.full((len(starts),c),np.nan)
    for i in range(0,len(starts),128):
        a=starts[i:i+128];z=a+widths
        sums=(dp[z]-dp[a]).sum(axis=1)
        counts=(mp[z]-mp[a]).sum(axis=1)
        np.divide(sums,counts,out=out[i:i+len(a)],where=counts>0)
    return out

def inference(samples,observed,constant,min_valid):
    finite_mask=np.isfinite(samples)
    counts=finite_mask.sum(axis=0)
    assert np.all(counts>=min_valid)
    non=~constant
    joint=finite_mask[:,non].all(axis=1)
    assert int(joint.sum())>=min_valid
    sd=np.zeros(len(observed))
    if non.any():
        sd[non]=samples[joint][:,non].std(axis=0,ddof=1)
        assert np.isfinite(sd[non]).all() and (sd[non]>0).all()
        mx=np.max(np.abs((samples[joint][:,non]-observed[non])/sd[non]),axis=1)
        critical=float(np.quantile(mx,.95,method="higher"))
    else:critical=0.
    nominal=np.nanquantile(samples,[.025,.975],axis=0,method="linear")
    nominal[:,constant]=observed[constant]
    adjusted=np.stack((observed-critical*sd,observed+critical*sd))
    assert np.isfinite(nominal).all() and np.isfinite(adjusted).all()
    return counts,int(joint.sum()),sd,nominal,adjusted,critical

def classify(delta,uppers):
    return "robust" if delta<0 and all(v<0 for v in uppers) else ("suggestive" if delta<0 else "no_observed_improvement")

def stats(contrasts,delta,mask,constant,observed,signs):
    critical_rows=[];results=[]
    for length in LENGTHS:
        rng=np.random.Generator(np.random.PCG64(SEED))
        starts=rng.integers(0,N,size=(DRAWS,(N+length-1)//length),dtype=np.int64)
        digest=hashlib.sha256(starts.astype("<i8",copy=False).tobytes(order="C")).hexdigest()
        draws=block_means(delta,mask,starts,length)
        counts,joint,sd,nominal,adjusted,critical=inference(draws,observed,constant,9500)
        critical_rows.append((length,joint,int((~constant).sum()),int(constant.sum()),critical,digest))
        results.append((counts,sd,nominal,adjusted))
    intervals=[];classification=[]
    for j,(sym,h,head,recipe,n,ref) in enumerate(contrasts):
        key=(sym,h,head,recipe)
        assert sum(signs[j])==n
        for length,(counts,sd,nominal,adjusted) in zip(LENGTHS,results):
            intervals.append((*key,length,int(length==336),n,int(counts[j]),observed[j],sd[j],nominal[0,j],nominal[1,j],adjusted[0,j],adjusted[1,j],*signs[j]))
        status=classify(observed[j],[r[3][1,j] for r in results])
        classification.append((*key,n,observed[j],relative(head,observed[j],ref),status))
    return intervals,critical_rows,classification

def selections(tasks,classification):
    result=[]
    for i,(key,n,means) in enumerate(tasks):
        choices=[j+1 for j,r in enumerate(classification[4*i:4*i+4]) if r[-1]=="robust"]
        j=min(choices,key=lambda q:(means[q],q)) if choices else 0
        result.append((*key,RECIPES[j],means[j],"robust" if choices else "retained_reference"))
    return result

def write(path,header,rows):
    with path.open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header)
        for r in rows:
            rr=[]
            for v in r:
                if isinstance(v,(float,np.floating)):
                    assert math.isfinite(v);rr.append(format(v,".17e"))
                else:rr.append(v)
            w.writerow(rr)

def selftest():
    d=np.array([[1.,0.,5.],[2.,0.,5.],[3.,0.,5.],[4.,0.,5.],[0.,0.,0.]])
    m=np.array([[1,1,1],[1,1,1],[1,1,1],[1,1,1],[0,0,0]])
    starts=np.array([[4,1],[0,3],[3,4],[1,2]],dtype=np.int64)
    got=block_means(d,m,starts,3)
    for row,ss in zip(got,starts):
        idx=np.concatenate([(ss[0]+np.arange(3))%5,(ss[1]+np.arange(2))%5])
        want=d[idx].sum(axis=0)/m[idx].sum(axis=0)
        assert np.array_equal(row,want)
    counts,joint,sd,nom,adj,crit=inference(got,np.array([2.5,0.,5.]),np.array([False,True,True]),4)
    assert joint==4 and sd[0]>0 and np.array_equal(adj[:,1:],[ [0.,5.],[0.,5.] ])
    assert classify(-1,[-.1,-.2,-.3])=="robust" and classify(-1,[-.1,0.,-.3])=="suggestive" and classify(0,[-1,-1,-1])=="no_observed_improvement"
    a=losses("quote",np.array([1.,0.]),np.array([[1.,2.],[0.,0.]]))
    assert a[0,0]==0 and a[0,1]>0 and np.all(a[1]==0)
    assert losses("rv",np.array([EPS]),np.array([[EPS]]))[0,0]==0
    task=[(("BTCUSDT",1,"rv"),1,np.array([5.,4.,3.,2.,1.]))]
    assert selections(task,[(None,"suggestive")]*3+[(None,"robust")])[0][3]=="joint_mlp"
    print("PASS_C055_SCORE_SYNTHETIC")

def main():
    panel,forecast,out=map(pathlib.Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    assert sha(panel)=="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
    metrics,attribution,tasks,contrasts,delta,mask,constant,observed,signs=collect(panel,forecast)
    intervals,critical,classification=stats(contrasts,delta,mask,constant,observed,signs)
    selection=selections(tasks,classification)
    assert (len(intervals),len(critical),len(classification),len(selection))==(216,3,72,18)
    files=[
        ("metrics.csv","symbol,horizon_hours,target,recipe,n,mean_loss",metrics),
        ("attribution.csv","symbol,horizon_hours,target,candidate,reference,n,delta",attribution),
        ("intervals.csv","symbol,horizon_hours,target,recipe,block_hours,primary,n,valid_draws,delta,bootstrap_sd,nominal_lo,nominal_hi,adjusted_lo,adjusted_hi,wins,ties,losses",intervals),
        ("critical.csv","block_hours,joint_valid_draws,nonconstant,constant,critical_value,starts_sha256",critical),
        ("classification.csv","symbol,horizon_hours,target,recipe,n,delta,relative_reduction,classification",classification),
        ("selection.csv","symbol,horizon_hours,target,recipe,mean_loss,classification",selection)]
    for name,header,rows in files:write(out/name,header.split(","),rows)
    paths=[("natural.csv",panel),("forecasts.csv",forecast)]+[(name,out/name) for name,_,_ in files]
    write(out/"fingerprints.csv",["artifact","sha256"],[(name,sha(path)) for name,path in paths])
    print("PASS_C055_SCORE 90 54 72 216 18 30000 zero assessment")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()
