#!/usr/bin/env python3
"""C051 independent aligned realized covariance audit; aggregate receipts only."""
import collections
import csv
import hashlib
import sys
from pathlib import Path
import numpy as np

assert np.__version__ == "2.3.5"
raw,panel,features,targets,out = map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
START=1577836800; TRAIN=1578441600; DEV=1704067200; END=1735689600
H=(1,6,24,168)
PARTS=(("train",TRAIN,DEV,(32289,32214,31944,29880)),
       ("development",DEV,END,(8783,8778,8760,8616)))
SYMS=("BTCUSDT","ETHUSDT")
size=(END-START)//300
errors=collections.defaultdict(float)
counts=collections.Counter()

def check(name,a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    e=np.abs(a-b)
    assert np.all(e<=1e-10+1e-8*np.abs(b)),f"numerical mismatch: {name}"
    errors[name]=max(errors[name],float(e.max()))
    counts[name]+=a.size

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            d.update(block)
    return d.hexdigest()

def closes(symbol):
    result=np.full(size,np.nan)
    last=None
    with (raw/(symbol+".csv")).open(newline="") as f:
        reader=csv.reader(f)
        assert next(reader)==["open_epoch","close","quote_volume","trades"]
        for row in reader:
            assert len(row)==4
            t=int(row[0])
            if t>=END:break
            assert START<=t and (t-START)%300==0 and (last is None or t>last)
            k=(t-START)//300
            price=float(row[1]);assert np.isfinite(price) and price>0 and np.isnan(result[k])
            result[k]=price;last=t
    return result

a,b=map(closes,SYMS)
# Eligibility is reconstructed independently using missing CLOSE counts, not Rust return masks.
missing=np.concatenate(([0],np.cumsum(~(np.isfinite(a)&np.isfinite(b)),dtype=np.int64)))
expected={}
for part,lo,hi,ns in PARTS:
    for h,n in zip(H,ns):
        origins=np.arange(lo,hi,3600,dtype=np.int64)
        z=(origins-START)//300
        keep=(origins+h*3600<hi)&(z-2017>=0)&(z+12*h<=size)
        origins,z=origins[keep],z[keep]
        origins=origins[missing[z+12*h]==missing[z-2017]]
        assert len(origins)==n,(part,h,len(origins),n)
        expected[part,h]=origins.tolist()

# Independently reconstruct returns with NumPy ufuncs on the aligned close grid.
# Missing endpoints propagate NaN, and every scored slice must be complete.
def returns(v):
    r=np.full_like(v,np.nan)
    with np.errstate(invalid="ignore",divide="ignore"):
        r[1:]=np.log(v[1:]/v[:-1])
    return r
x,y=returns(a),returns(b)
del a,b,missing

panel_header=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]
panel_header += [f"past_{v}_{h}" for h in H for v in ("return","rv","quote","trades")]
panel_header += ["future_return","future_rv","future_quote","future_trades"]
old={}
with panel.open(newline="") as f:
    reader=csv.DictReader(f);assert reader.fieldnames==panel_header
    for row in reader:
        part=row["partition"]
        if part=="assessment":continue
        s,h,o=row["symbol"],int(row["horizon_hours"]),int(row["origin_epoch"])
        assert s in SYMS and (part,h) in expected
        k=s,part,h,o
        assert k not in old
        values=np.array([float(row[f"past_rv_{j}"]) for j in H]+[float(row["future_rv"])])
        assert np.isfinite(values).all() and (values>=0).all()
        old[k]=values
assert len(old)==322528
for s in SYMS:
    for (part,h),origins in expected.items():
        assert all((s,part,h,o) in old for o in origins)

def direct(left,right,lag):
    u,v=x[left:right],y[left:right]
    assert len(u)==right-left and len(u)>0
    assert np.isfinite(u).all() and np.isfinite(v).all()
    aa=float(np.dot(u,u));bb=float(np.dot(v,v));cc=float(np.dot(u,v))
    den=float(np.sqrt(aa*bb))
    assert aa>=0 and bb>=0 and abs(cc)<=den+1e-10+1e-8*den
    if not lag:return np.array([aa,bb,cc])
    d=0.
    if aa>0 and bb>0:
        d=float(np.clip(np.dot(u[:-1],v[1:])/den,-1,1)-np.clip(np.dot(v[:-1],u[1:])/den,-1,1))
    assert abs(d)<=2
    return np.array([aa,bb,cc,d])

def validate(v,lag):
    assert np.isfinite(v).all()
    aa,bb,cc=v[:3]
    assert aa>=0 and bb>=0
    den=np.sqrt(aa*bb)
    assert abs(cc)<=den+1e-10+1e-8*den
    if lag:assert abs(v[3])<=2

cache={};nf=nt=0
with features.open(newline="") as f:
    reader=csv.reader(f)
    assert next(reader)==["partition","origin_epoch"]+[f"past_{v}_{h}" for h in H for v in ("a","b","c","d")]
    for part,_,_,_ in PARTS:
        for o in expected[part,1]:
            row=next(reader);assert len(row)==18 and row[:2]==[part,str(o)]
            vals=np.asarray(row[2:],dtype=float).reshape(4,4)
            z=(o-START)//300
            for j,h in enumerate(H):
                ref=direct(z-12*h,z,True)
                validate(vals[j],True)
                for k,name in enumerate(("a","b","c","d")):
                    check(f"feature_{name}",vals[j,k],ref[k])
            assert (part,o) not in cache
            cache[part,o]=vals
            nf+=1
    assert next(reader,None) is None
assert nf==41072

with targets.open(newline="") as f:
    reader=csv.reader(f)
    assert next(reader)==["partition","horizon_hours","origin_epoch","future_a","future_b","future_c"]
    for part,_,_,_ in PARTS:
        for h in H:
            for o in expected[part,h]:
                row=next(reader);assert len(row)==6 and row[:3]==[part,str(h),str(o)]
                vals=np.asarray(row[3:],dtype=float);validate(vals,False)
                z=(o-START)//300
                ref=direct(z,z+12*h,False)
                for k,name in enumerate(("a","b","c")):
                    check(f"target_{name}",vals[k],ref[k])
                for j,s in enumerate(SYMS):
                    ref_panel=old.pop((s,part,h,o))
                    check("panel_past_rv",cache[part,o][:,j],ref_panel[:4])
                    check("panel_future_rv",vals[j],ref_panel[4])
                nt+=1
    assert next(reader,None) is None
assert nt==161264 and not old
assert all(counts[f"feature_{v}"]==nf*4 for v in "abcd")
assert all(counts[f"target_{v}"]==nt for v in "abc")
assert counts["panel_past_rv"]==nt*8 and counts["panel_future_rv"]==nt*2
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
write("feature-audit.csv",["quantity","comparisons","max_abs_discrepancy"],
      [(k,counts[k],errors[k]) for k in sorted(counts)])
write("support.csv",["partition","horizon_hours","eligible_origins"],
      [(part,h,len(expected[part,h])) for part,_,_,_ in PARTS for h in H])
write("fingerprints.csv",["artifact","sha256"],
      [(name,sha(path)) for name,path in (("panel",panel),("features",features),("targets",targets))])
gate="PASS_COV_FEATURE_REPLAY 41072 161264 657152 483792 zero assessment"
(out/"gate.log").write_text(gate+"\n")
print(gate)
