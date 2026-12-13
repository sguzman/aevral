#!/usr/bin/env python3
"""C053 independent tail probability reconstruction; development labels never parsed."""
import collections,csv,hashlib,sys
from pathlib import Path
import numpy as np

assert np.__version__=="2.3.5"
features,targets,forecasts,thresholds,calendar,fits,residuals,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
H=(1,6,24,168);SYMS=("BTCUSDT","ETHUSDT");PART=("train","development")
EVENT=("lower_return","upper_return","drawdown","large_move")
REC=("empirical_static","calendar_rate","empirical_persistence","empirical_multiscale","ridge_event")
SCALE=("persistence","multiscale")
N=((32289,32214,31944,29880),(8783,8778,8760,8616))
TRAIN=1578441600;DEV=1704067200;END=1735689600
counts=collections.Counter();errors=collections.defaultdict(float)

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):d.update(b)
    return d.hexdigest()

def compare(name,a,b,exact=False):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),name
    d=np.abs(a-b)
    assert (a==b).all() if exact else (d<=1e-10+1e-8*np.abs(b)).all(),(name,float(d.max()))
    counts[name]+=a.size;errors[name]=max(errors[name],float(d.max()))

def origin(o,p,k):
    lo,hi=(TRAIN,DEV) if p==0 else (DEV,END)
    assert o%3600==0 and lo<=o and o+H[k]*3600<hi

def chronological_mean(a):
    total=0.
    for v in a:total+=float(v)
    return total/len(a)

def scales(f,k):
    rv=f[:,:,1]
    sp=np.sqrt(np.maximum(rv[:,k],1e-12))
    total=np.zeros(len(f))
    for j,w in enumerate((.5,.25,.15,.10)):
        total=total+((w*rv[:,j])*float(H[k]))/float(H[j])
    sm=np.sqrt(np.maximum(total,1e-12))
    return np.column_stack((sp,sm))

def buckets(o):
    return 24*((o//86400+3)%7)+(o//3600)%24

def design(f,o,e):
    a=2*np.pi*((o//3600)%24)/24
    b=2*np.pi*((o//86400+3)%7)/7
    own=f[:,:,0] if e<2 else np.log(np.maximum(f[:,:,e],1e-6))
    return np.column_stack((np.log(np.maximum(f[:,:,1],1e-12)),own,np.sin(a),np.cos(a),np.sin(b),np.cos(b)))

def empirical(z,mu,s,q,e):
    # Independent batched lower/upper bound search over transformed values.
    # Separate multiply and add; do not invert q through s.
    n=len(z);lo=np.zeros(len(s),dtype=np.int64);hi=np.full(len(s),n,dtype=np.int64)
    while np.any(lo<hi):
        active=lo<hi
        mid=(lo+hi)//2
        v=np.add(mu,np.multiply(s,z[np.minimum(mid,n-1)]))
        move=active&((v<q) if e==0 else (v<=q))
        lo=np.where(move,mid+1,lo)
        hi=np.where(active&~move,mid,hi)
    return lo if e==0 else n-lo

def boundary_tests():
    z=np.array([-3.,-1.,-.1,0.,0.,.1,1.,3.])
    s=np.array([1e-6,.3,1.,10.])
    cases=0
    for mu in (-1.,0.,.2):
        for k,scale in enumerate(s):
            for v in z:
                q=mu+float(scale)*float(v)
                for e in range(4):
                    got=empirical(z,mu,s,q,e)
                    brute=np.array([sum((mu+float(w)*float(x)<q) if e==0 else (mu+float(w)*float(x)>q) for x in z) for w in s])
                    assert np.array_equal(got,brute)
                    cases+=len(s)
    return cases

synthetic=boundary_tests()
assert sha(features)=="c7b5f84777e4ce4d183b2c7db15a157c5b25c4eaa543952fd779dc3e1841ac42"
assert sha(targets)=="174d1898673716d6c0b2987662d1a21e295e394443319d5cdafdf90ad7409c18"
cache={}
with features.open(newline="") as f:
    it=csv.reader(f)
    assert next(it)==["symbol","partition","origin_epoch"]+[f"past_{v}_{h}" for h in H for v in ("return","rv","drawdown","large_move")]
    last=None
    for row in it:
        assert len(row)==19
        s,p,o=SYMS.index(row[0]),PART.index(row[1]),int(row[2])
        origin(o,p,0);key=(s,p,o);assert last is None or key>last;last=key
        a=np.asarray(row[3:],dtype=float).reshape(4,4)
        assert np.isfinite(a).all() and (a[:,1:]>=0).all()
        cache[key]=a
assert len(cache)==82144
groups={}
with targets.open(newline="") as f:
    it=csv.reader(f)
    assert next(it)==["symbol","partition","horizon_hours","origin_epoch","future_return","future_drawdown","future_large_move"]
    last=None
    for row in it:
        assert len(row)==7
        s,p,k,o=SYMS.index(row[0]),PART.index(row[1]),H.index(int(row[2])),int(row[3])
        origin(o,p,k);key=(s,p,k,o);assert last is None or key>last;last=key
        y=None
        if p==0:
            y=np.asarray(row[4:],dtype=float)
            assert np.isfinite(y).all() and (y[1:]>=0).all()
        groups.setdefault((s,p,k),[]).append((o,cache[s,p,o],y))
assert len(groups)==16
data={}
used=set()
for (s,p,k),v in groups.items():
    assert len(v)==N[p][k]
    o=np.array([r[0] for r in v],dtype=np.int64)
    assert np.array_equal(o,np.array([r[0] for r in groups[1-s,p,k]]))
    if p==1:assert np.array_equal(o,DEV+3600*np.arange(len(v))) and all(r[2] is None for r in v)
    if k==0:used.update((s,p,int(x)) for x in o)
    data[s,p,k]=(o,np.stack([r[1] for r in v]),np.stack([r[2] for r in v]) if p==0 else None)
assert used==set(cache)
del groups,cache,used

def open_rows(path,header):
    f=path.open(newline="");it=csv.reader(f);assert next(it)==header.split(",");return f,it

streams=[
    open_rows(forecasts,"symbol,horizon_hours,event,origin_epoch,recipe,probability,event_count"),
    open_rows(thresholds,"symbol,horizon_hours,event,train_n,rank,threshold,location,event_n,tie_n,rate"),
    open_rows(calendar,"symbol,horizon_hours,event,bucket,train_n,event_n,probability"),
    open_rows(fits,"symbol,horizon_hours,event,feature_index,train_n,mean,sd,coefficient,y_mean,normal_residual"),
    open_rows(residuals,"symbol,horizon_hours,event,scale,rank,value")]
pr,tr,cr,fr,rr=[it for _,it in streams]
summary=[];npred=nres=ncount=nfit=ncal=nth=0
for s,sym in enumerate(SYMS):
    for k,h in enumerate(H):
        ot,ft,yt=data[s,0,k];od,fd,yd=data[s,1,k]
        assert yd is None
        n=len(ot);m=len(od)
        st,sd=scales(ft,k),scales(fd,k)
        bt,bd=buckets(ot),buckets(od)
        for e,event in enumerate(EVENT):
            key=[sym,str(h),event]
            y=yt[:,0 if e<2 else e-1]
            rank=(n*(5 if e==0 else 95)+99)//100-1
            q=float(np.sort(y)[rank]);mu=chronological_mean(y) if e<2 else 0.
            ey=(y<q if e==0 else y>q).astype(float)
            ne=int(ey.sum());ties=int(np.count_nonzero(y==q));rate=ne/n
            assert 0<ne<n
            row=next(tr)
            assert len(row)==10 and row[:5]==key+[str(n),str(rank)] and row[7:9]==[str(ne),str(ties)]
            compare("threshold",float(row[5]),q,True)
            compare("location",float(row[6]),mu,True)
            compare("rate",float(row[9]),rate,True);nth+=1
            bc=np.bincount(bt,minlength=168);ec=np.bincount(bt,weights=ey,minlength=168).astype(int)
            cp=(ec+24*rate)/(bc+24)
            for b in range(168):
                row=next(cr);assert len(row)==7 and row[:6]==key+[str(b),str(bc[b]),str(ec[b])]
                compare("calendar",float(row[6]),cp[b]);ncal+=1
            ref_counts=[np.full(m,ne,dtype=np.int64)]
            for j,scale_name in enumerate(SCALE):
                z=np.sort((y-mu)/st[:,j])
                actual=np.empty(n)
                for i in range(n):
                    row=next(rr);assert len(row)==6 and row[:5]==key+[scale_name,str(i)]
                    actual[i]=float(row[5])
                compare("sorted_residual",actual,z)
                assert np.all(actual[1:]>=actual[:-1])
                ref_counts.append(empirical(z,mu,sd[:,j],q,e));nres+=n
            x=design(ft,ot,e);xd=design(fd,od,e)
            xm=x.mean(axis=0);xs=x.std(axis=0)
            const=np.all(x==x[0],axis=0);xs[const]=0
            denom=np.where(const,1.,xs)
            z=(x-xm)/denom;zd=(xd-xm)/denom
            z[:,const]=0;zd[:,const]=0
            G=(z.T@z)/n+.1*np.eye(12);rhs=(z.T@(ey-rate))/n
            L=np.linalg.cholesky(G);coef=np.linalg.solve(L.T,np.linalg.solve(L,rhs))
            lim=1e-8*(1+np.max(np.abs(rhs)))
            assert np.max(np.abs(G@coef-rhs))<=lim
            ar=np.empty((12,5))
            for j in range(12):
                row=next(fr);assert len(row)==10 and row[:5]==key+[str(j),str(n)]
                ar[j]=[float(v) for v in row[5:]]
            compare("fit_mean",ar[:,0],xm);compare("fit_sd",ar[:,1],xs)
            compare("fit_coefficient",ar[:,2],coef);compare("fit_intercept",ar[:,3],np.full(12,rate))
            assert np.all(np.isfinite(ar[:,4])) and np.all((ar[:,4]>=0)&(ar[:,4]<=lim))
            assert np.all(ar[:,4]==ar[0,4]) and np.max(np.abs(G@ar[:,2]-rhs))<=lim
            nfit+=1
            ref=np.column_stack((ref_counts[0]/n,cp[bd],ref_counts[1]/n,ref_counts[2]/n,np.clip(rate+zd@coef,0,1)))
            actual=np.empty_like(ref);got_counts=np.empty((m,3),dtype=np.int64)
            for i,o in enumerate(od):
                for j,r in enumerate(REC):
                    row=next(pr);assert len(row)==7 and row[:5]==key+[str(o),r]
                    actual[i,j]=float(row[5])
                    if j in (0,2,3):got_counts[i,(0,2,3).index(j)]=int(row[6])
                    else:assert row[6]==""
            assert np.isfinite(actual).all() and ((actual>=0)&(actual<=1)).all()
            for j,r in enumerate(REC):
                compare("probability_"+r,actual[:,j],ref[:,j])
                summary.append((sym,h,event,r,m,float(np.max(np.abs(actual[:,j]-ref[:,j])))))
            for j in range(3):
                compare("empirical_count",got_counts[:,j],ref_counts[j],True)
                ncount+=m
            npred+=m*5
for f,it in streams:
    assert next(it,None) is None;f.close()
assert (npred,nres,ncount,nfit,ncal,nth,len(summary))==(1397480,2021232,838488,32,5376,32,160)
assert counts["empirical_count"]==838488 and counts["sorted_residual"]==2021232
assert sum(counts["probability_"+r] for r in REC)==1397480
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("replay.csv",["quantity","comparisons","max_abs_discrepancy"],[(k,counts[k],errors[k]) for k in sorted(counts)])
write("forecast-audit.csv",["symbol","horizon_hours","event","recipe","n","max_abs_discrepancy"],summary)
write("synthetic.csv",["test","comparisons"],[("strict_transformed_boundary",synthetic)])
write("fingerprints.csv",["artifact","sha256"],[(k,sha(v)) for k,v in (("features",features),("targets",targets),("forecasts",forecasts),("thresholds",thresholds),("calendar",calendar),("fits",fits),("residuals",residuals))])
gate="PASS_TAIL_PREDICT_REPLAY 32 160 32 1397480 2021232 838488 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
