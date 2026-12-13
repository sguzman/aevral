#!/usr/bin/env python3
"""C053 independent direct-close-slice numerical replay, no scores."""
import collections,csv,hashlib,sys
from pathlib import Path
import numpy as np
assert np.__version__=="2.3.5"
raw,panel,features,targets,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
START=1577836800;TRAIN=1578441600;DEV=1704067200;END=1735689600
H=(1,6,24,168);SYMS=("BTCUSDT","ETHUSDT")
PARTS=(("train",TRAIN,DEV,(32289,32214,31944,29880)),
       ("development",DEV,END,(8783,8778,8760,8616)))
SIZE=(END-START)//300
counts=collections.Counter();errors=collections.defaultdict(float)

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):d.update(block)
    return d.hexdigest()

def check(name,actual,ref,exact=False):
    a,b=np.asarray(actual,dtype=float),np.asarray(ref,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),name
    e=np.abs(a-b)
    assert np.all(a==b) if exact else np.all(e<=1e-10+1e-8*np.abs(b)),name
    counts[name]+=a.size
    errors[name]=max(errors[name],float(e.max()))

def load_closes(sym):
    v=np.full(SIZE,np.nan);last=None
    with (raw/(sym+".csv")).open(newline="") as f:
        it=csv.reader(f);assert next(it)==["open_epoch","close","quote_volume","trades"]
        for row in it:
            assert len(row)==4
            t=int(row[0])
            if t>=END:break
            assert t>=START and (t-START)%300==0 and (last is None or t>last)
            j=(t-START)//300;c=float(row[1])
            assert np.isfinite(c) and c>0 and np.isnan(v[j])
            v[j]=c;last=t
    return v

closes={s:load_closes(s) for s in SYMS}
expected={}
for s,v in closes.items():
    missing=np.concatenate(([0],np.cumsum(~np.isfinite(v),dtype=np.int64)))
    for p,lo,hi,ns in PARTS:
        for h,n in zip(H,ns):
            o=np.arange(lo,hi,3600,dtype=np.int64);z=(o-START)//300
            keep=(o+h*3600<hi)&(z>=2017)&(z+12*h<=SIZE)
            o,z=o[keep],z[keep]
            o=o[missing[z+12*h]==missing[z-2017]]
            assert len(o)==n,(s,p,h,len(o),n)
            expected[s,p,h]=o
for p,_,_,_ in PARTS:
    for h in H:assert np.array_equal(expected[SYMS[0],p,h],expected[SYMS[1],p,h])

# Independently read the original panel; exact ordered keys and original copied values.
assert sha(panel)=="1faca02bee9ba8b1f9b005d6cca59ef77ecc0fdb90aedab2ec7eba46a737fc88"
header=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]
header += [f"past_{v}_{h}" for h in H for v in ("return","rv","quote","trades")]
header += ["future_return","future_rv","future_quote","future_trades"]
old={k:[] for k in expected}
with panel.open(newline="") as f:
    it=csv.DictReader(f);assert it.fieldnames==header
    for r in it:
        p=r["partition"]
        if p=="assessment":continue
        s,h,o=r["symbol"],int(r["horizon_hours"]),int(r["origin_epoch"])
        k=s,p,h;assert k in expected
        i=len(old[k]);assert i<len(expected[k]) and o==expected[k][i]
        assert int(r["hour_utc"])==(o//3600)%24 and int(r["weekday_utc"])==(o//86400+3)%7
        values=[float(r[f"past_{v}_{j}"]) for j in H for v in ("return","rv")]+[float(r["future_return"])]
        old[k].append(values)
assert sum(map(len,old.values()))==322528
old={k:np.asarray(v,dtype=float) for k,v in old.items()}
for k,a in old.items():
    assert a.shape==(len(expected[k]),9) and np.isfinite(a).all() and (a[:,1:8:2]>=0).all()

def direct(v,origins,h,past):
    # Batched complete close slices, including the initial endpoint.
    z=(origins-START)//300
    left=z-12*h-1 if past else z-1
    offsets=np.arange(12*h+1,dtype=np.int64)
    ans=np.empty((len(z),4))
    for start in range(0,len(z),128):
        w=v[left[start:start+128,None]+offsets[None,:]]
        assert np.isfinite(w).all() and (w>0).all()
        rr=np.log(w[:,1:]/w[:,:-1])
        ans[start:start+len(w),0]=np.log(w[:,-1]/w[:,0])
        ans[start:start+len(w),1]=np.sum(rr*rr,axis=1)
        ans[start:start+len(w),2]=np.max(np.log(np.maximum.accumulate(w,axis=1)/w),axis=1)
        ans[start:start+len(w),3]=np.max(np.abs(rr),axis=1)
    assert np.isfinite(ans).all() and (ans[:,1:]>=0).all()
    return ans

cache={};nf=nt=0
with features.open(newline="") as f:
    it=csv.reader(f)
    assert next(it)==["symbol","partition","origin_epoch"]+[f"past_{v}_{h}" for h in H for v in ("return","rv","drawdown","large_move")]
    for s in SYMS:
        for p,_,_,_ in PARTS:
            origins=expected[s,p,1];n=len(origins);a=np.empty((n,4,4))
            for i,o in enumerate(origins):
                row=next(it);assert len(row)==19 and row[:3]==[s,p,str(o)]
                a[i]=np.asarray(row[3:],dtype=float).reshape(4,4)
            assert np.isfinite(a).all() and (a[:,:,1:]>=0).all()
            for j,h in enumerate(H):
                ref=direct(closes[s],origins,h,True)
                for k,name in enumerate(("return","rv","drawdown","large_move")):check("feature_"+name,a[:,j,k],ref[:,k])
            cache[s,p]=a;nf+=n
    assert next(it,None) is None

with targets.open(newline="") as f:
    it=csv.reader(f)
    assert next(it)==["symbol","partition","horizon_hours","origin_epoch","future_return","future_drawdown","future_large_move"]
    for s in SYMS:
        for p,_,_,_ in PARTS:
            for h in H:
                origins=expected[s,p,h];n=len(origins);a=np.empty((n,3))
                for i,o in enumerate(origins):
                    row=next(it);assert len(row)==7 and row[:4]==[s,p,str(h),str(o)]
                    a[i]=[float(v) for v in row[4:]]
                assert np.isfinite(a).all() and (a[:,1:]>=0).all()
                ref=direct(closes[s],origins,h,False)
                for j,k,name in ((0,0,"return"),(1,2,"drawdown"),(2,3,"large_move")):check("target_"+name,a[:,j],ref[:,k])
                indices=np.searchsorted(expected[s,p,1],origins)
                assert np.all(indices<len(expected[s,p,1])) and np.array_equal(expected[s,p,1][indices],origins)
                orig=old.pop((s,p,h))
                check("panel_past_return",cache[s,p][indices,:,0],orig[:,0:8:2],exact=True)
                check("panel_past_rv",cache[s,p][indices,:,1],orig[:,1:8:2],exact=True)
                check("panel_future_return",a[:,0],orig[:,8],exact=True)
                nt+=n
    assert next(it,None) is None
assert (nf,nt)==(82144,322528) and not old
assert all(counts["feature_"+v]==nf*4 for v in ("return","rv","drawdown","large_move"))
assert all(counts["target_"+v]==nt for v in ("return","drawdown","large_move"))
assert counts["panel_past_return"]==counts["panel_past_rv"]==nt*4 and counts["panel_future_return"]==nt
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("path-audit.csv",["quantity","comparisons","max_abs_discrepancy"],[(k,counts[k],errors[k]) for k in sorted(counts)])
write("support.csv",["symbol","partition","horizon_hours","eligible_origins"],[(s,p,h,len(expected[s,p,h])) for s in SYMS for p,_,_,_ in PARTS for h in H])
write("fingerprints.csv",["artifact","sha256"],[(k,sha(v)) for k,v in (("panel",panel),("features",features),("targets",targets))])
gate="PASS_TAIL_PATH_REPLAY 82144 322528 1314304 967584 zero assessment"
(out/"gate.log").write_text(gate+"\n");print(gate)
