"""C052 independent joint-panel and Cholesky forecast replay; no development labels."""
import collections,csv,hashlib,sys
from pathlib import Path
import numpy as np

assert np.__version__=="2.3.5"
panel,prior,pred,cal,fits,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
H=(1,6,24,168); TASK=("BTCUSDT","ETHUSDT","spread")
REC=("zero_half","mean_rate","calendar","ridge_own","ridge_joint","ridge_scaled_joint")
HEAD=("point","direction"); P=(8,20,28)
N=((32289,32214,31944,29880),(8783,8778,8760,8616))
START=1578441600;DEV=1704067200;END=1735689600;EPS=1e-12
errors=collections.defaultdict(float);counts=collections.Counter()

def close(name,a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    e=np.abs(a-b)
    assert (e<=1e-10+1e-8*np.abs(b)).all(),f"{name}: {e.max()}"
    counts[name]+=a.size;errors[name]=max(errors[name],float(e.max()))

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):d.update(block)
    return d.hexdigest()

assert sha(panel)=="1faca02bee9ba8b1f9b005d6cca59ef77ecc0fdb90aedab2ec7eba46a737fc88"
assert sha(prior)=="e745cc22c8a59e8c97dd03ef7baebf59bb370d34be244c7504ba3a662ce69960"
expected_header=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in H for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
groups=collections.defaultdict(list);last={}
with panel.open(newline="") as f:
    it=csv.DictReader(f);assert it.fieldnames==expected_header
    for row in it:
        part=row["partition"]
        if part=="assessment":continue
        p=("train","development").index(part)
        sym=TASK.index(row["symbol"]);assert sym<2
        h=int(row["horizon_hours"]);assert h in H
        o=int(row["origin_epoch"]);lo,hi=(START,DEV) if p==0 else (DEV,END)
        assert o%3600==0 and lo<=o and o+3600*h<hi
        assert int(row["hour_utc"])==o//3600%24 and int(row["weekday_utc"])==(o//86400+3)%7
        key=p,h,sym;assert o>last.get(key,-1);last[key]=o
        r=[float(row[f"past_return_{j}"]) for j in H]
        v=[float(row[f"past_rv_{j}"]) for j in H]
        assert np.isfinite(r).all() and np.isfinite(v).all() and min(v)>=0
        y=float(row["future_return"]) if p==0 else None
        if p==0:assert np.isfinite(y)
        groups[key].append((o,r,v,y))
assert len(groups)==16
data={}
support=[]
for p in range(2):
    for k,h in enumerate(H):
        a,b=groups.pop((p,h,0)),groups.pop((p,h,1))
        assert len(a)==len(b)==N[p][k]
        oa=np.array([r[0] for r in a],dtype=np.int64)
        ob=np.array([r[0] for r in b],dtype=np.int64)
        assert np.array_equal(oa,ob)
        if p==1:assert np.array_equal(oa,DEV+3600*np.arange(N[p][k]))
        r=np.stack(([z[1] for z in a],[z[1] for z in b]),axis=1)
        v=np.stack(([z[2] for z in a],[z[2] for z in b]),axis=1)
        y=np.column_stack(([z[3] for z in a],[z[3] for z in b])) if p==0 else None
        data[p,h]=(oa,r,v,y)
        support.append((("train","development")[p],h,len(oa)))
del groups,a,b
controls={}
mapping={"reference":0,"training_mean":1,"calendar_mean":2,"ridge_l10":3}
with prior.open(newline="") as f:
    it=csv.DictReader(f)
    assert it.fieldnames==["symbol","horizon_hours","target","recipe","origin_epoch","prediction"]
    for row in it:
        if row["target"]!="return" or row["recipe"] not in mapping:continue
        t=TASK.index(row["symbol"]);assert t<2
        h=int(row["horizon_hours"]);assert h in H
        o=int(row["origin_epoch"]);i=(o-DEV)//3600
        assert o%3600==0 and 0<=i<N[1][H.index(h)]
        key=t,h,o,mapping[row["recipe"]]
        val=float(row["prediction"]);assert key not in controls and np.isfinite(val)
        controls[key]=val
assert len(controls)==279496

def design(o,r,v,t):
    if t<2:u,w=r[:,t],r[:,1-t];q,s=v[:,t],v[:,1-t]
    else:
        u=r[:,0]-r[:,1];w=(r[:,0]+r[:,1])/2
        q=v[:,0]+v[:,1];s=q/4
    q=np.sqrt(np.maximum(q,EPS));s=np.sqrt(np.maximum(s,EPS))
    hr=(o//3600)%24;dy=(o//86400+3)%7
    ha=2*np.pi*hr/24;da=2*np.pi*dy/7
    x=np.column_stack((u,np.sin(ha),np.cos(ha),np.sin(da),np.cos(da),w,np.log(np.maximum(q*q,EPS)),np.log(np.maximum(s*s,EPS)),u/q,w/s))
    assert x.shape==(len(o),28) and np.isfinite(x).all()
    return x,24*dy+hr

def ridge(x,y,xd):
    n,p=x.shape;mu=x.mean(axis=0);sd=x.std(axis=0,ddof=0)
    sd[np.all(x==x[0],axis=0)]=0
    safe=np.where(sd==0,1.,sd)
    z=(x-mu)/safe;zd=(xd-mu)/safe
    z[:,sd==0]=0;zd[:,sd==0]=0
    ym=y.mean();G=z.T@z/n+.1*np.eye(p);rhs=z.T@(y-ym)/n
    L=np.linalg.cholesky(G);coef=np.linalg.solve(L.T,np.linalg.solve(L,rhs))
    lim=1e-8*(1+np.max(np.abs(rhs)))
    assert np.max(np.abs(G@coef-rhs))<=lim
    return mu,sd,coef,ym,G,rhs,lim,ym+zd@coef

summary=[];total=nfit=ncoef=ncal=0
with pred.open(newline="") as pf,cal.open(newline="") as cf,fits.open(newline="") as ff:
    pr=csv.reader(pf);cr=csv.reader(cf);fr=csv.reader(ff)
    assert next(pr)==["task","horizon_hours","origin_epoch","recipe","point","probability"]
    assert next(cr)==["task","horizon_hours","bucket","train_n","point","probability"]
    assert next(fr)==["task","horizon_hours","recipe","head","train_n","feature_index","mean","sd","coefficient","y_mean","normal_residual"]
    for t,task in enumerate(TASK):
        for h in H:
            ot,rt,vt,yt=data[0,h];od,rd,vd,_=data[1,h]
            n,m=len(ot),len(od)
            x,bt=design(ot,rt,vt,t);xd,bd=design(od,rd,vd,t)
            y=yt[:,t] if t<2 else yt[:,0]-yt[:,1]
            yy=np.column_stack((y,y>0));g=yy.mean(axis=0)
            ns=np.bincount(bt,minlength=168)
            sums=np.column_stack([np.bincount(bt,weights=yy[:,i],minlength=168) for i in range(2)])
            calendar=(sums+24*g)/(ns[:,None]+24)
            for b in range(-1,168):
                row=next(cr);assert len(row)==6 and row[:4]==[task,str(h),str(b),str(n if b==-1 else ns[b])]
                close("calibration",row[4:],g if b==-1 else calendar[b]);ncal+=1
            ref=np.empty((m,6,2));ref[:,0]=[0,.5];ref[:,1]=g;ref[:,2]=calendar[bd]
            for j,p in enumerate(P):
                for head in range(2):
                    mu,sd,coef,ym,G,rhs,lim,yhat=ridge(x[:,:p],yy[:,head],xd[:,:p])
                    receipt=[]
                    for i in range(p):
                        row=next(fr);assert len(row)==11 and row[:6]==[task,str(h),REC[j+3],HEAD[head],str(n),str(i)]
                        receipt.append([float(v) for v in row[6:]])
                    receipt=np.array(receipt);assert np.isfinite(receipt).all()
                    for name,a,b in (("fit_mean",receipt[:,0],mu),("fit_sd",receipt[:,1],sd),("fit_coefficient",receipt[:,2],coef),("fit_intercept",receipt[:,3],np.full(p,ym))):close(name,a,b)
                    assert np.all((receipt[:,4]>=0)&(receipt[:,4]<=lim))
                    assert np.all(receipt[:,4]==receipt[0,4]) and np.all(receipt[:,3]==receipt[0,3])
                    assert np.max(np.abs(G@receipt[:,2]-rhs))<=lim
                    ref[:,j+3,head]=yhat if head==0 else np.clip(yhat,0,1)
                    nfit+=1;ncoef+=p
            actual=np.empty_like(ref)
            for i,o in enumerate(od):
                for j,recipe in enumerate(REC):
                    row=next(pr);assert len(row)==6 and row[:4]==[task,str(h),str(o),recipe]
                    actual[i,j]=[float(v) for v in row[4:]]
            assert np.isfinite(actual).all() and ((actual[:,:,1]>=0)&(actual[:,:,1]<=1)).all()
            for j,recipe in enumerate(REC):
                close("forecast_point",actual[:,j,0],ref[:,j,0])
                close("forecast_probability",actual[:,j,1],ref[:,j,1])
                err=np.max(np.abs(actual[:,j]-ref[:,j]),axis=0)
                summary.append((task,h,recipe,m,*err))
            if t<2:
                for j in range(4):
                    baseline=[controls.pop((t,h,int(o),j)) for o in od]
                    close("c047_point_control",actual[:,j,0],baseline)
            total+=m*6
    assert next(pr,None) is None and next(cr,None) is None and next(fr,None) is None
assert not controls and (total,nfit,ncoef,ncal,len(summary))==(628866,72,1344,2028,72)
assert counts["forecast_point"]==counts["forecast_probability"]==628866
assert counts["calibration"]==4056 and counts["c047_point_control"]==279496
for name in ("fit_mean","fit_sd","fit_coefficient","fit_intercept"):assert counts[name]==1344

def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("support.csv",["partition","horizon_hours","joint_origins"],support)
write("forecast-audit.csv",["task","horizon_hours","recipe","forecasts","max_abs_point","max_abs_probability"],summary)
write("replay.csv",["quantity","comparisons","max_abs_discrepancy"],[(k,counts[k],errors[k]) for k in sorted(counts)])
write("fingerprints.csv",["artifact","sha256"],[(name,sha(path)) for name,path in (("panel",panel),("prior",prior),("forecasts",pred),("calibration",cal),("fits",fits))])
gate="PASS_DIRECTION_PREDICT_REPLAY 12 72 72 628866 1257732 279496 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
