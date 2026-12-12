#!/usr/bin/env python3
"""C051 independent covariance prediction replay; no development labels parsed."""
import collections,csv,hashlib,sys
from pathlib import Path
import numpy as np

assert np.__version__=="2.3.5"
features,targets,marginals,predictions,calibration,fits,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
H=(1,6,24,168); PARTS=("train","development")
N=((32289,32214,31944,29880),(8783,8778,8760,8616))
START=1578441600;DEV=1704067200;END=1735689600
EPS=1e-12
REC=("static_cov","persistence_cov","multiscale_cov","static_corr_strong","persistence_corr_strong","multiscale_corr_strong","shrink_corr_strong","factor_multiscale","ridge_corr_strong","ridge_lag_corr_strong")
errors=collections.defaultdict(float);counts=collections.Counter()

def check(name,a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    e=np.abs(a-b)
    assert np.all(e<=1e-10+1e-8*np.abs(b)),f"{name}: max error {e.max()}"
    errors[name]=max(errors[name],float(e.max()));counts[name]+=a.size

def origin(o,p,h):
    o=int(o);lo,hi=(START,DEV) if p==0 else (DEV,END)
    assert o%3600==0 and lo<=o and o+3600*h<hi
    return o

def observed(m):
    assert np.isfinite(m).all()
    a,b,c=np.moveaxis(m,-1,0)
    assert (a>=0).all() and (b>=0).all()
    den=np.sqrt(a*b)
    assert (np.abs(c)<=den+1e-10+1e-8*den).all()

def corr(m):
    a,b,c=np.moveaxis(m,-1,0)
    den=np.sqrt(a*b)
    r=np.zeros_like(den)
    np.divide(c,den,out=r,where=(a>0)&(b>0))
    return np.clip(r,-.99,.99)

def spd(m):
    assert np.isfinite(m).all()
    a,b,c=np.moveaxis(m,-1,0)
    assert (a>0).all() and (b>0).all() and (a*b-c*c>0).all()

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):d.update(block)
    return d.hexdigest()

F={}
with features.open(newline="") as f:
    reader=csv.reader(f)
    assert next(reader)==["partition","origin_epoch"]+[f"past_{v}_{h}" for h in H for v in "abcd"]
    last=(-1,-1)
    for row in reader:
        assert len(row)==18
        p=PARTS.index(row[0]);o=origin(row[1],p,1);key=(p,o)
        assert key>last;last=key
        v=np.array(row[2:],dtype=float).reshape(4,4)
        observed(v[:,:3]);assert np.isfinite(v).all() and (np.abs(v[:,3])<=2).all()
        F[key]=v
assert len(F)==41072
for p in range(2):assert sum(k[0]==p for k in F)==N[p][0]
T={h:[] for h in H};D={h:[] for h in H}
with targets.open(newline="") as f:
    reader=csv.reader(f)
    assert next(reader)==["partition","horizon_hours","origin_epoch","future_a","future_b","future_c"]
    last=(-1,-1,-1)
    for row in reader:
        assert len(row)==6
        p=PARTS.index(row[0]);h=int(row[1]);assert h in H
        o=origin(row[2],p,h);key=(p,h,o);assert key>last and (p,o) in F;last=key
        if p==0:
            s=np.array(row[3:],dtype=float);observed(s);T[h].append((o,s))
        else:
            D[h].append(o) # intentionally ignore development outcome fields
for i,h in enumerate(H):assert len(T[h])==N[0][i] and len(D[h])==N[1][i]
assert set(F)=={(0,o) for o,_ in T[1]}|{(1,o) for o in D[1]}

M={}
dkeys={h:set(D[h]) for h in H}
with marginals.open(newline="") as f:
    reader=csv.DictReader(f)
    assert reader.fieldnames==["symbol","horizon_hours","target","recipe","origin_epoch","prediction"]
    for row in reader:
        if row["target"]!="rv":continue
        h=int(row["horizon_hours"]);assert h in H
        if row["recipe"]!=("multiscale" if h==1 else "ridge_l10"):continue
        s=("BTCUSDT","ETHUSDT").index(row["symbol"]);o=origin(row["origin_epoch"],1,h)
        k=h,o,s;assert o in dkeys[h] and k not in M
        v=float(row["prediction"]);assert np.isfinite(v) and v>=EPS;M[k]=v
assert len(M)==69874

def design(orig,feat,lag):
    hr=2*np.pi*((orig//3600)%24)/24
    day=2*np.pi*((orig//86400+3)%7)/7
    z=np.column_stack((np.arctanh(corr(feat[:,:,:3])),np.sin(hr),np.cos(hr),np.sin(day),np.cos(day)))
    if lag:z=np.column_stack((z,feat[:,:,3]))
    return z

def ridge(x,y,xd):
    n,p=x.shape;mu=x.mean(axis=0);sd=x.std(axis=0,ddof=0)
    sd[np.all(x==x[0],axis=0)]=0.
    safe=np.where(sd==0,1.,sd)
    z=(x-mu)/safe;zd=(xd-mu)/safe
    z[:,sd==0]=0.;zd[:,sd==0]=0.
    ym=y.mean();G=z.T@z/n+0.1*np.eye(p);rhs=z.T@(y-ym)/n
    L=np.linalg.cholesky(G);coef=np.linalg.solve(L.T,np.linalg.solve(L,rhs))
    lim=1e-8*(1+np.max(np.abs(rhs)))
    assert np.max(np.abs(G@coef-rhs))<=lim
    return mu,sd,coef,ym,G,rhs,lim,np.clip(np.tanh(ym+zd@coef),-.99,.99)

def joint(v,r):
    return np.column_stack((v,r*np.sqrt(v[:,0]*v[:,1])))

summary=[];total=nfit=ncoef=0
with predictions.open(newline="") as pf,calibration.open(newline="") as cf,fits.open(newline="") as ff:
    pr=csv.reader(pf);cr=csv.reader(cf);fr=csv.reader(ff)
    assert next(pr)==["horizon_hours","origin_epoch","recipe","a","b","c"]
    assert next(cr)==["horizon_hours","train_n","k_a","k_b","k_c","g","beta"]
    assert next(fr)==["horizon_hours","recipe","train_n","feature_index","mean","sd","coefficient","y_mean","normal_residual"]
    for k,h in enumerate(H):
        n=len(T[h]);m=len(D[h])
        tr_o=np.array([o for o,_ in T[h]],dtype=np.int64)
        de_o=np.array(D[h],dtype=np.int64)
        train_s=np.array([s for _,s in T[h]])
        tr_f=np.array([F[0,int(o)] for o in tr_o]);de_f=np.array([F[1,int(o)] for o in de_o])
        K=train_s.mean(axis=0);gh=float(corr(K));beta=K[2]/max(K[0],EPS)
        row=next(cr);assert len(row)==7 and row[:2]==[str(h),str(n)]
        check("calibration",np.array(row[2:],float),np.r_[K,gh,beta])
        y=np.arctanh(corr(train_s));ridges=[]
        for j in range(2):
            lag=j==1
            x=design(tr_o,tr_f,lag);xd=design(de_o,de_f,lag)
            mu,sd,coef,ym,G,rhs,lim,r=ridge(x,y,xd)
            p=x.shape[1];assert p==8+4*j
            receipt=[]
            for i in range(p):
                row=next(fr);assert len(row)==9 and row[:4]==[str(h),REC[8+j],str(n),str(i)]
                receipt.append([float(v) for v in row[4:]])
            receipt=np.array(receipt);assert np.isfinite(receipt).all()
            check("fit_mean",receipt[:,0],mu);check("fit_sd",receipt[:,1],sd)
            check("fit_coefficient",receipt[:,2],coef);check("fit_intercept",receipt[:,3],np.full(p,ym))
            assert np.all((receipt[:,4]>=0)&(receipt[:,4]<=lim))
            assert np.all(receipt[:,4]==receipt[0,4])
            assert np.max(np.abs(G@receipt[:,2]-rhs))<=lim
            ncoef+=p;nfit+=1;ridges.append(r)
        t=de_f[:,k,:3]
        w=np.array([.5,.25,.15,.10])*h/np.array(H)
        ms=np.einsum("j,ijk->ik",w,de_f[:,:,:3])
        v=np.array([[M.pop((h,int(o),s)) for s in range(2)] for o in de_o])
        gt=corr(t);gm=corr(ms)
        a,b,c=ms.T
        # Independent factor residual calculation as a quadratic form.
        transform=np.array([-beta,1.])
        matrices=np.empty((m,2,2));matrices[:,0,0]=a;matrices[:,1,1]=b
        matrices[:,0,1]=matrices[:,1,0]=c
        residual=np.einsum("j,ijk,k->i",transform,matrices,transform)
        bound=1e-12+1e-10*(np.abs(b)+np.abs(2*beta*c)+np.abs(beta*beta*a))
        assert (residual>=-bound).all()
        factor=np.column_stack((a,beta*beta*a+np.maximum(residual,0),beta*a))
        ref=np.stack((np.broadcast_to(K,(m,3)),t,ms,joint(v,np.full(m,gh)),joint(v,gt),joint(v,gm),joint(v,(gh+gm)/2),factor,joint(v,ridges[0]),joint(v,ridges[1])),axis=1).copy()
        ref[:,:,:2]+=EPS;spd(ref)
        actual=np.empty_like(ref)
        for i,o in enumerate(de_o):
            for j,recipe in enumerate(REC):
                row=next(pr);assert len(row)==6 and row[:3]==[str(h),str(o),recipe]
                actual[i,j]=[float(v) for v in row[3:]]
        spd(actual)
        for j in (3,4,5,6,8,9):
            assert np.array_equal(actual[:,j,:2],v+EPS)
            assert np.array_equal(actual[:,j,:2],actual[:,3,:2])
        for j,recipe in enumerate(REC):
            err=np.abs(actual[:,j]-ref[:,j]).max(axis=0)
            check("matrix_entries",actual[:,j],ref[:,j])
            summary.append((h,recipe,m,*err))
        total+=m*10
    assert next(pr,None) is None and next(cr,None) is None and next(fr,None) is None
assert not M and total==349370 and nfit==8 and ncoef==80 and len(summary)==40
assert counts["matrix_entries"]==1048110 and counts["calibration"]==20
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("prediction-audit.csv",["horizon_hours","recipe","forecasts","max_abs_a","max_abs_b","max_abs_c"],summary)
write("fit-audit.csv",["quantity","comparisons","max_abs_discrepancy"],[(k,counts[k],errors[k]) for k in sorted(counts)])
write("fingerprints.csv",["artifact","sha256"],[(name,sha(path)) for name,path in (("features",features),("targets",targets),("marginals",marginals),("predictions",predictions),("calibration",calibration),("fits",fits))])
gate="PASS_COV_PREDICT_REPLAY 4 40 8 349370 1048110 zero assessment"
(out/"gate.log").write_text(gate+"\n")
print(gate)
