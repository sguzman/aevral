"""Independent C056 feature, support and ridge replay."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import csv, hashlib, math, pathlib, sys
from collections import defaultdict
import numpy as np
SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24)
TS=("rv","quote","trades")
REC=("prior_reference","raw_ridge","dct_ridge","haar_ridge","raw_dct_ridge","raw_haar_ridge")
DEV,END=1704067200,1735689600
EPS=1e-12
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in (1,6,24,168) for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(f,head):
    r=csv.reader(f);assert next(r)==head;return r
def channel(a):
    tr=int(a[3]);assert 0<=tr<2**64
    x=np.array([float(a[0]),math.log(max(float(a[1]),EPS)),math.log1p(float(a[2])),math.log1p(tr)])
    assert np.isfinite(x).all();return x
def panel(path):
    hourly={};rows=defaultdict(list)
    with open(path,encoding="ascii",newline="") as f:
        for r in read(f,HEADER):
            s,p,h,o=r[0],r[1],int(r[2]),int(r[3])
            assert s in SYMS and p in ("train","development") and o%3600==0
            assert (o+h*3600<=DEV) if p=="train" else (o>=DEV and o+h*3600<=END)
            if h==1:
                key=s,p,o;assert key not in hourly;hourly[key]=channel(r[6:10])
            if h in HS:
                if p=="train":
                    y=[math.log(max(float(r[23]),EPS)),math.log1p(float(r[24])),math.log1p(int(r[25]))]
                else:
                    assert r[22:]==["0"]*4;y=None
                rows[s,p,h].append((o,y))
    return hourly,rows
def windows(s,p,h,hour,rows):
    origins=[];values=[];ys=[]
    for o,y in rows[s,p,h]:
        keys=[(v,p,o-3600*k) for v in SYMS for k in range(24)]
        if not all(k in hour for k in keys):continue
        origins.append(o);values.append([hour[s,p,o-3600*k] for k in range(23,-1,-1)])
        if y is not None:ys.append(y)
    o=np.array(origins,dtype=np.int64);assert len(o)>0 and np.all(np.diff(o)>0)
    return o,np.asarray(values).transpose(0,2,1),np.asarray(ys)
def scale_fit(x):
    m=x.mean(axis=0);sd=np.sqrt(((x-m)**2).mean(axis=0))
    const=np.all(x==x[0],axis=0);m=np.where(const,x[0],m);sd=np.where(const,0.,sd)
    return m,sd
def scale(x,m,sd):
    return np.divide(x-m,sd,out=np.zeros_like(x),where=sd!=0)
def clock(o):
    a=(o//3600%24)*math.tau/24;b=((o//86400+3)%7)*math.tau/7
    return np.column_stack((np.sin(a),np.cos(a),np.sin(b),np.cos(b)))
def features(x,o,kind):
    raw=x.reshape(len(x),-1)
    if kind in (2,4):
        i=np.arange(24);k=np.arange(24)[:,None]
        basis=np.cos(np.pi*(i+.5)*k/24)*np.where(k==0,math.sqrt(1/24),math.sqrt(2/24))
        z=x@basis.T
        dc=np.concatenate([z[:,:,:4],*[np.log1p(np.mean(z[:,:,a:b]**2,axis=2,keepdims=True)) for a,b in ((4,8),(8,16),(16,24))]],axis=2).reshape(len(x),-1)
    if kind in (3,5):
        parts=[]
        for w in (2,4,8):
            blocks=x.reshape(len(x),4,24//w,w)
            d=(blocks[:,:,:,:w//2].sum(axis=3)-blocks[:,:,:,w//2:].sum(axis=3))/math.sqrt(w)
            parts.append((np.log1p((d*d).mean(axis=2)),d[:,:,-1]))
        ha=np.stack([v for pair in parts for v in pair],axis=2).reshape(len(x),-1)
    if kind==1:v=raw
    elif kind==2:v=dc
    elif kind==3:v=ha
    elif kind==4:v=np.column_stack((raw,dc))
    else:v=np.column_stack((raw,ha))
    return np.column_stack((v,clock(o)))
def buckets(o):return (o//3600%24)+24*((o//86400+3)%7)
def seasonal(y,b):
    offsets=np.zeros((168,3))
    for t in (1,2):
        g=y[:,t].mean()
        offsets[:,t]=(np.bincount(b,weights=y[:,t],minlength=168)+24*g)/(np.bincount(b,minlength=168)+24)
    return offsets
def prior_refs(a,b):
    out={}
    for path,activity,pin in ((a,False,"e745cc22c8a59e8c97dd03ef7baebf59bb370d34be244c7504ba3a662ce69960"),(b,True,"c6896313046679e290dcee63c9042407d1650882aa8c2f8449652220a9174791")):
        assert sha(path)==pin
        with open(path,encoding="ascii",newline="") as f:
            for r in read(f,["symbol","horizon_hours","target","recipe","origin_epoch","prediction"]):
                s,h,t,recipe,o=r[:5];h=int(h)
                if h not in HS or t not in TS or activity!=(t!="rv"):continue
                choice=("seasonal_combined" if h==24 and (s==SYMS[0] or t=="quote") else "seasonal_own") if activity else ("multiscale" if h==1 else "ridge_l10")
                if recipe==choice:
                    key=s,h,t,int(o);assert key not in out;out[key]=float(r[5])
    assert len(out)==157926
    return out
def near(a,b,atol=1e-10,rtol=1e-8):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    d=np.abs(a-b);assert np.all(d<=atol+rtol*np.abs(b)),float(d.max())
    return float(d.max(initial=0))
def writer(p,head,rows):
    with open(p,"w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(head);w.writerows(rows)
def selftest():
    x=np.arange(24,dtype=float)[None,None,:]/24
    x=np.repeat(x,4,axis=1);o=np.array([DEV])
    assert [features(x,o,k).shape[1] for k in range(1,6)]==[100,32,28,128,124]
    basis=np.cos(np.pi*(np.arange(24)+.5)*np.arange(24)[:,None]/24)*np.where(np.arange(24)[:,None]==0,math.sqrt(1/24),math.sqrt(2/24))
    near(np.sum((x@basis.T)**2),np.sum(x*x))
    assert abs(features(x,o,3)[0,1]+1/24/math.sqrt(2))<1e-12
    m,d=scale_fit(np.ones((4,2)));assert np.array_equal(scale(np.ones((4,2)),m,d),np.zeros((4,2)))
    hour={(s,"train",k*3600):np.zeros(4) for s in SYMS for k in range(24)}
    rows={("BTCUSDT","train",1):[(23*3600,[0.,0.,0.])]}
    assert len(windows("BTCUSDT","train",1,hour,rows)[0])==1
    del hour["ETHUSDT","train",3600]
    try:windows("BTCUSDT","train",1,hour,rows)
    except AssertionError:pass
    else:raise AssertionError("gap accepted")
    hour["ETHUSDT","train",3600]=np.zeros(4)
    before=windows("BTCUSDT","train",1,hour,rows)[1]
    hour["BTCUSDT","train",24*3600]=np.ones(4)*999
    assert np.array_equal(before,windows("BTCUSDT","train",1,hour,rows)[1])
    off=seasonal(np.array([[1.,2.,4.],[3.,4.,8.]]),np.array([0,1]))
    assert off[0,0]==0 and abs(off[0,1]-(2+24*3)/25)<1e-12 and off[2,1]==3
    a=features(x,o,4);x2=x.copy();x2[0,0,-1]+=1
    assert not np.array_equal(a,features(x2,o,4))
    print("PASS_C056_REPLAY_SYNTHETIC")
def main():
    blind,c047,c049,out,evidence=map(pathlib.Path,sys.argv[1:])
    evidence.mkdir(parents=True,exist_ok=True)
    hour,rows=panel(blind);refs=prior_refs(c047,c049)
    errors=defaultdict(float);support=[];nforecast=ncoef=0
    with open(out/"forecasts.csv",encoding="ascii",newline="") as pf,open(out/"coefficients.csv",encoding="ascii",newline="") as cf:
        pred=read(pf,["symbol","horizon_hours","target","origin_epoch","recipe","transformed_prediction","prediction"])
        coef=read(cf,["symbol","horizon_hours","target","recipe","index","value"])
        for s in SYMS:
            for h in HS:
                ot,xt,y=windows(s,"train",h,hour,rows);od,xd,_=windows(s,"development",h,hour,rows)
                for p,o in (("train",ot),("development",od)):
                    total=len(rows[s,p,h]);support.append([s,h,p,total,len(o),total-len(o)])
                flat=xt.transpose(0,2,1).reshape(-1,4);cm,cs=scale_fit(flat)
                xt=scale(xt,cm[:,None],cs[:,None]);xd=scale(xd,cm[:,None],cs[:,None])
                bt=buckets(ot);bd=buckets(od);offsets=seasonal(y,bt)
                yy=y-offsets[bt]
                coefs=[];preds=[]
                for k in range(1,6):
                    x=features(xt,ot,k);z=features(xd,od,k);m,sd=scale_fit(x)
                    x=scale(x,m,sd);z=scale(z,m,sd)
                    design=np.column_stack((np.ones(len(x)),x))
                    gram=design.T@design/len(x);gram[1:,1:]+=.1*np.eye(x.shape[1])
                    rhs=design.T@yy/len(x);l=np.linalg.cholesky(gram)
                    beta=np.linalg.solve(l.T,np.linalg.solve(l,rhs))
                    residual=np.max(np.abs(gram@beta-rhs))
                    assert residual<=1e-8*(1+np.max(np.abs(rhs)))
                    coefs.append(beta);preds.append(beta[0]+z@beta[1:]+offsets[bd])
                for k,beta in enumerate(coefs,1):
                    for t,target in enumerate(TS):
                        for j,v in enumerate(beta[:,t]):
                            r=next(coef);assert r[:5]==[s,str(h),target,REC[k],str(j)]
                            errors["coefficient"]=max(errors["coefficient"],near(float(r[5]),v));ncoef+=1
                for t,target in enumerate(TS):
                    for i,o in enumerate(od):
                        key=[s,str(h),target,str(o)]
                        r=next(pred);assert r[:5]==key+[REC[0]] and r[5]==""
                        assert float(r[6])==refs[s,h,target,int(o)];nforecast+=1
                        for k,z in enumerate(preds,1):
                            r=next(pred);assert r[:5]==key+[REC[k]]
                            v=float(z[i,t]);raw=max(math.exp(v),EPS) if t==0 else max(math.expm1(v),0.)
                            errors["transformed_prediction"]=max(errors["transformed_prediction"],near(float(r[5]),v))
                            errors["raw_prediction"]=max(errors["raw_prediction"],near(float(r[6]),raw,1e-10 if t==0 else 1e-5))
                            nforecast+=1
        assert next(pred,None) is None and next(coef,None) is None
    with open(out/"support.csv",encoding="ascii",newline="") as f:
        assert list(read(f,["symbol","horizon_hours","partition","natural","retained","dropped"]))==[[str(v) for v in r] for r in support]
    writer(evidence/"support.csv",["symbol","horizon_hours","partition","natural","retained","dropped"],support)
    writer(evidence/"replay.csv",["quantity","max_abs_discrepancy"],sorted(errors.items()))
    files={"blind.csv":blind,"c047.csv":c047,"c049.csv":c049,**{n:out/n for n in ("forecasts.csv","coefficients.csv","support.csv")}}
    writer(evidence/"fingerprints.csv",["artifact","sha256"],[(n,sha(p)) for n,p in files.items()])
    print(f"PASS_C056_REPLAY 90 {nforecast} {ncoef} zero assessment")
if __name__=="__main__":
    if sys.argv[1:]==["--selftest"]:selftest()
    else:main()
