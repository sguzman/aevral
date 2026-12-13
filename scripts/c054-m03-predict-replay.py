"""C054 M03 independent train-only forecast replay; all row-level files scratch-only."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import csv, datetime as dt, hashlib, math, pathlib, sys
from collections import defaultdict
import numpy as np

SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24,168)
HEADS=("point","direction","rv","quote","trades")
RECIPES=("spot","basis","derivatives_activity","all_derivatives")
COLS=(list(range(24)),list(range(27)),list(range(24))+[27,28],list(range(29)))
TRAIN=((31881,31806,31536,29472),(32217,32142,31872,29808))
START,DEV,END=1577836800,1704067200,1735689600
EPS=1e-12
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[
    f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+[
    "future_return","future_rv","future_quote","future_trades",
    "trade_spot_log_basis","mark_index_log_spread","mark_spot_log_spread","futures_quote_1","futures_trades_1"]
PRED=["symbol","horizon_hours","head","origin_epoch","recipe","transformed_prediction","prediction"]
SAN=["symbol","horizon_hours","head","origin_epoch","prediction"]
CAL=["symbol","horizon_hours","head","bucket","train_n","offset"]
FIT=["symbol","horizon_hours","head","recipe","train_n","dev_n","feature_index","mean","sd","coefficient","y_mean","normal_residual"]

def finite(s):
    v=float(s)
    assert math.isfinite(v)
    return v

def nonneg(s):
    v=finite(s)
    assert v>=0
    return v

def integer(s):
    n=int(s)
    assert 0<=n<2**64
    return n

def decode(row,training):
    assert len(row)==31
    o=int(row[3])
    day=dt.datetime.fromtimestamp(o,dt.timezone.utc)
    assert (int(row[4]),int(row[5]))==(day.hour,day.weekday())
    x=[];past=[]
    for j in range(6,22,4):
        r=finite(row[j]);v=nonneg(row[j+1]);q=nonneg(row[j+2]);n=integer(row[j+3])
        past.append((v,q,n))
        var=max(v,EPS)
        x.extend((r,math.log(var),math.log1p(q),math.log1p(n),r/math.sqrt(var)))
    a=2*math.pi*day.hour/24
    b=2*math.pi*day.weekday()/7
    x.extend((math.sin(a),math.cos(a),math.sin(b),math.cos(b)))
    x.extend((finite(row[26]),finite(row[27]),finite(row[28]),math.log1p(nonneg(row[29])),math.log1p(integer(row[30]))))
    y=None
    if training:
        r=finite(row[22])
        y=(r,float(r>0),math.log(max(nonneg(row[23]),EPS)),math.log1p(nonneg(row[24])),math.log1p(integer(row[25])))
    assert all(map(math.isfinite,x))
    return o,24*day.weekday()+day.hour,x,past,y

def read_csv(f,header):
    r=csv.reader(f)
    assert next(r)==header
    return r

def load(path):
    data={}
    with path.open("r",encoding="ascii",newline="") as f:
        reader=read_csv(f,HEADER)
        for si,sym in enumerate(SYMS):
            for part in ("train","development"):
                training=part=="train"
                for hi,h in enumerate(HS):
                    n=TRAIN[si][hi] if training else 8784-h
                    origins=np.empty(n,dtype=np.int64)
                    buckets=np.empty(n,dtype=np.int64)
                    x=np.empty((n,29))
                    past=np.empty((n,4,3))
                    y=np.empty((n,5)) if training else None
                    last=-1
                    for j in range(n):
                        row=next(reader)
                        assert row[:3]==[sym,part,str(h)]
                        o,b,xx,pp,yy=decode(row,training)
                        lo,cutoff=(1578441600,DEV) if training else (DEV,END)
                        assert o%3600==0 and o>=lo and o-168*3600-300>=START and o+h*3600<cutoff and o>last
                        if not training:
                            assert o==DEV+3600*j and yy is None
                        origins[j]=o;buckets[j]=b;x[j]=xx;past[j]=pp
                        if training:y[j]=yy
                        last=o
                    data[sym,part,h]=(origins,buckets,x,past,y)
        assert next(reader,None) is None
    return data

def standardize(train,dev,cols):
    x=train[:,cols]
    mean=x.mean(axis=0)
    constant=(x==x[0]).all(axis=0)
    sd=np.sqrt(np.mean(np.square(x-mean),axis=0))
    sd[constant]=0
    assert np.isfinite(mean).all() and np.isfinite(sd).all() and (sd[~constant]>0).all()
    denom=np.where(constant,1.,sd)
    z=(x-mean)/denom
    dz=(dev[:,cols]-mean)/denom
    z[:,constant]=0.;dz[:,constant]=0.
    gram=(z.T@z)/len(z)+.1*np.eye(len(cols))
    l=np.linalg.cholesky(gram)
    return mean,sd,z,dz,gram,l,constant

def calibration(y,buckets):
    global_mean=float(y.mean())
    counts=np.bincount(buckets,minlength=168)
    sums=np.bincount(buckets,weights=y,minlength=168)
    offsets=(sums+24*global_mean)/(counts+24)
    assert counts.sum()==len(y) and np.isfinite(offsets).all()
    return global_mean,counts,offsets

def solve(design,y):
    mean,sd,z,dz,g,l,constant=design
    ym=float(y.mean())
    rhs=(z.T@(y-ym))/len(y)
    coef=np.linalg.solve(l.T,np.linalg.solve(l,rhs))
    coef[constant]=0.
    residual=float(np.max(np.abs(g@coef-rhs)))
    bound=1e-8*(1+float(np.max(np.abs(rhs))))
    assert np.isfinite(coef).all() and math.isfinite(residual) and residual<=bound
    return ym,coef,residual,rhs,bound,ym+dz@coef

def inverse(head,z):
    assert np.isfinite(z).all()
    if head==0:p=z
    elif head==1:p=np.clip(z,0,1)
    elif head==2:p=np.maximum(EPS,np.exp(z))
    else:p=np.maximum(0,np.expm1(z))
    assert np.isfinite(p).all()
    return p

def domain(head,p):
    assert math.isfinite(p)
    if head==1:assert 0<=p<=1
    if head==2:assert p>=EPS
    if head>=3:assert p>=0

def write(path,header,rows):
    with path.open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def selftest():
    a=["1"]*31
    a[:6]=["BTCUSDT","development","1",str(DEV),"0","0"]
    first=decode(a,False)
    a[22:26]=["bad"]*4
    second=decode(a,False)
    assert first==second and first[-1] is None
    x=np.array([first[2],second[2]])
    d=standardize(x,x,COLS[3])
    ym,coef,res,rhs,bound,z=solve(d,np.array([2.,4.]))
    assert np.all(coef==0) and np.all(d[1]==0) and np.all(z==3.)
    g,c,o=calibration(np.array([2.,4.]),np.array([0,1]))
    assert g==3 and o[0]==74/25 and o[2]==3
    assert np.array_equal(inverse(1,np.array([-2.,2.])),[0.,1.])
    assert inverse(2,np.array([-100.]))[0]==EPS and inverse(3,np.array([-2.]))[0]==0
    print("PASS_C054_PREDICT_REPLAY_SYNTHETIC")

def main():
    panel,forecast,sanity,cal,fit,out=map(pathlib.Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    assert sha(panel)=="cb6a6795a9d44d1e7a4d433932bbe7a626f127c824f2615cac4d26041537949d"
    data=load(panel)
    report=defaultdict(lambda:[0,0.])
    diagnostics=[]
    def equal(name,a,b):
        assert a==b,(name,a,b)
        report[name][0]+=1
    def near(name,a,b,atol=1e-10):
        a=float(a);b=float(b);d=abs(a-b)
        assert math.isfinite(a) and math.isfinite(b) and d<=atol+1e-8*abs(b),(name,a,b,d)
        r=report[name];r[0]+=1;r[1]=max(r[1],d)
    tasks=models=npred=nsan=ncal=nfit=0
    with forecast.open(encoding="ascii",newline="") as pf,sanity.open(encoding="ascii",newline="") as sf,cal.open(encoding="ascii",newline="") as cf,fit.open(encoding="ascii",newline="") as ff:
        pr=read_csv(pf,PRED);sr=read_csv(sf,SAN);cr=read_csv(cf,CAL);fr=read_csv(ff,FIT)
        for sym in SYMS:
            for hi,h in enumerate(HS):
                to,tb,tx,tp,ty=data[sym,"train",h]
                do,db,dx,dp,dy=data[sym,"development",h]
                assert dy is None
                nt,nd=len(to),len(do)
                designs=[standardize(tx,dx,cols) for cols in COLS]
                for head,name in enumerate(HEADS):
                    tasks+=1
                    y=ty[:,head]
                    g,counts,offsets=calibration(y,tb)
                    base=[sym,str(h),name]
                    r=next(cr);assert len(r)==6
                    equal("calibration_key",r[:5],base+["-1",str(nt)])
                    near("calibration_offset",r[5],g);ncal+=1
                    if head>=3:
                        for b in range(168):
                            r=next(cr);assert len(r)==6
                            equal("calibration_key",r[:5],base+[str(b),str(counts[b])])
                            near("calibration_offset",r[5],offsets[b]);ncal+=1
                    yt=y-offsets[tb] if head>=3 else y
                    zs=[];ps=[]
                    for recipe,d,cols in zip(RECIPES,designs,COLS):
                        models+=1
                        mean,sd,_,_,gram,_,constant=d
                        ym,coef,res,rhs,bound,z=solve(d,yt)
                        observed_coef=[];observed_res=[]
                        for j in range(len(cols)):
                            r=next(fr);assert len(r)==12
                            equal("fit_key",r[:7],base+[recipe,str(nt),str(nd),str(j)])
                            near("fit_mean",r[7],mean[j]);near("fit_sd",r[8],sd[j]);near("fit_coefficient",r[9],coef[j]);near("fit_y_mean",r[10],ym)
                            obs_sd=finite(r[8]);obs_coef=finite(r[9]);obs_res=nonneg(r[11])
                            if constant[j]:assert obs_sd==0 and obs_coef==0
                            else:assert obs_sd>0
                            assert obs_res<=bound
                            observed_coef.append(obs_coef);observed_res.append(obs_res)
                            nfit+=1
                        assert len(set(observed_res))==1
                        assert float(np.max(np.abs(gram@np.array(observed_coef)-rhs)))<=bound
                        report["fit_residual_bound"][0]+=1
                        diagnostics.append(base+[recipe,nt,nd,len(cols),format(res,".17e")])
                        if head>=3:z=z+offsets[db]
                        zs.append(z);ps.append(inverse(head,z))
                    if head==0:sp=np.zeros(nd)
                    elif head==1:sp=np.full(nd,g)
                    elif head==2:sp=np.maximum(dp[:,hi,0],EPS)
                    else:sp=dp[:,hi,head-2]
                    tol=1e-5 if head>=3 else 1e-10
                    for j,o in enumerate(do):
                        key=base+[str(o)]
                        r=next(sr);assert len(r)==5
                        equal("sanity_key",r[:4],key)
                        v=finite(r[4]);domain(head,v);near("sanity_prediction",v,sp[j],tol);nsan+=1
                        for k,recipe in enumerate(RECIPES):
                            r=next(pr);assert len(r)==7
                            equal("forecast_key",r[:5],key+[recipe])
                            near("transformed_prediction",r[5],zs[k][j])
                            p=finite(r[6]);domain(head,p);near("prediction",p,ps[k][j],tol);npred+=1
        for reader in (pr,sr,cr,fr):assert next(reader,None) is None
    assert (tasks,models,npred,nsan,ncal,nfit)==(40,160,1397480,349370,2728,4240)
    for name,n in (("transformed_prediction",npred),("prediction",npred),("sanity_prediction",nsan),("calibration_offset",ncal),("fit_mean",nfit),("fit_sd",nfit),("fit_coefficient",nfit),("fit_y_mean",nfit),("fit_residual_bound",models)):
        assert report[name][0]==n
    write(out/"replay.csv",["quantity","comparison_count","max_abs_discrepancy"],[(k,n,format(d,".17e")) for k,(n,d) in sorted(report.items())])
    write(out/"diagnostics.csv",["symbol","horizon_hours","head","recipe","train_n","dev_n","dimension","normal_residual"],diagnostics)
    write(out/"fingerprints.csv",["artifact","sha256"],[(n,sha(p)) for n,p in zip(("matched.csv","forecasts.csv","sanity.csv","calibration.csv","fits.csv"),(panel,forecast,sanity,cal,fit))])
    print("PASS_C054_PREDICT_REPLAY 40 160 1397480 349370 2728 4240 zero assessment")

if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()
