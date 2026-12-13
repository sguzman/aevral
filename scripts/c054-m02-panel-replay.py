"""C054 M02 independent, exhaustive direct-sum numerical replay (scratch inputs)."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import csv, datetime as dt, hashlib, math, pathlib, sys
from collections import defaultdict
import numpy as np

START=1577836800
END=1735689600
HS=(1,6,24,168)
SYMS=("BTCUSDT","ETHUSDT")
FAMILIES=("klines","markPriceKlines","indexPriceKlines")
PARTS=(("train",1578441600,1704067200,(32289,32214,31944,29880)),
       ("development",1704067200,END,(8783,8778,8760,8616)))
NAMES=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[
    f"past_{v}_{h}" for h in HS for v in ("return","rv","quote","trades")]+[
    "future_return","future_rv","future_quote","future_trades"]
EXTRA=["trade_spot_log_basis","mark_index_log_spread","mark_spot_log_spread","futures_quote_1","futures_trades_1"]
COV=["symbol","partition","horizon_hours","natural_n","matched_n","excluded_n","missing_trade_n","missing_mark_n","missing_index_n"]
BATCH=128
MAX_U64=2**64-1

def rows(path):
    with path.open("r",encoding="ascii",newline="") as f:
        yield from csv.DictReader(f)

def load(path,step,origin,activity):
    first=START+step if origin else START
    size=(END-START)//step
    close=np.full(size,np.nan)
    quote=np.zeros(size)
    trades=np.zeros(size,dtype=np.uint64)
    prior=first-step
    total_trades=0
    with path.open("r",encoding="ascii",newline="") as f:
        reader=csv.reader(f)
        header=["origin_epoch" if origin else "open_epoch","close"]+(
            ["quote_volume","trades"] if activity else [])
        assert next(reader)==header,path
        for r in reader:
            assert len(r)==len(header),path
            t=int(r[0])
            assert first<=t<first+step*size and t>prior and (t-first)%step==0,path
            prior=t
            j=(t-first)//step
            c=float(r[1])
            assert math.isfinite(c) and c>0,path
            close[j]=c
            if activity:
                q=float(r[2]); n=int(r[3])
                assert math.isfinite(q) and q>=0 and 0<=n<=MAX_U64,path
                quote[j]=q;trades[j]=n;total_trades+=n
    assert total_trades<=MAX_U64,path
    return close,quote,trades

def gap_indices(path,sym):
    result=set()
    for r in rows(path):
        if r["symbol"]!=sym or r["month"]>="2025-01":continue
        a,z=int(r["start_utc_epoch"]),int(r["end_exclusive_utc_epoch"])
        assert START<=a<z<=END and (a-START)%300==0 and (z-a)%300==0
        result.update(range((a-START)//300,(z-START)//300))
    return result

def months():
    for year in range(2020,2025):
        for month in range(1,13):
            a=dt.datetime(year,month,1,tzinfo=dt.timezone.utc)
            z=dt.datetime(year+(month==12),month%12+1,1,tzinfo=dt.timezone.utc)
            yield f"{year}-{month:02d}",(int(a.timestamp())-START)//3600,(int(z.timestamp())-START)//3600

def direct(c,q,n,rv,starts,width):
    # Every interval is explicitly gathered and reduced; no numeric prefix differences.
    idx=starts[:,None]+np.arange(width)[None,:]
    assert np.isfinite(c[idx]).all() and np.isfinite(c[starts-1]).all()
    return (np.log(c[starts+width-1]/c[starts-1]),
            np.sum(rv[idx],axis=1,dtype=np.float64),
            np.sum(q[idx],axis=1,dtype=np.float64),
            np.sum(n[idx],axis=1,dtype=np.uint64))

def line(f):
    b=f.readline()
    assert b.endswith(b"\n") and b"\r" not in b,"missing/noncanonical CSV line"
    return b[:-1]

def check_header(f,names):
    assert line(f)==",".join(names).encode("ascii")

def exact(fields):
    return [int(v) for v in fields]

def write(path,header,data):
    with path.open("w",encoding="ascii",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(data)

def fingerprint(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    spot,futures,natural,matched,coverage,out=map(pathlib.Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=True)
    evidence=defaultdict(lambda:[0,0.0])
    def equal(name,observed,expected):
        assert observed==expected,(name,observed,expected)
        evidence[name][0]+=1
    def near(name,observed,expected):
        d=abs(observed-expected)
        assert math.isfinite(observed) and math.isfinite(expected) and d<=1e-10+1e-8*abs(expected),(name,observed,expected,d)
        v=evidence[name];v[0]+=1;v[1]=max(v[1],d)
    def batch_near(name,observed,expected):
        d=np.abs(observed-expected)
        assert np.isfinite(observed).all() and np.isfinite(expected).all(),name
        assert np.all(d<=1e-10+1e-8*np.abs(expected)),(name,float(d.max()))
        v=evidence[name];v[0]+=len(d);v[1]=max(v[1],float(d.max()))
    def batch_exact(name,observed,expected):
        assert np.array_equal(observed,expected),name
        evidence[name][0]+=len(expected)
    # Independently bind raw spot gaps and monthly futures counts to frozen receipts.
    parents={}
    for y in range(2020,2025):
        for r in rows(pathlib.Path(f"results/C054/m01/{y}/intersections.csv")):
            key=(r["symbol"],r["month"]);assert key not in parents
            parents[key]=tuple(int(r[k]) for k in ("trade_hours","mark_hours","index_hours","matched_hours"))
    assert len(parents)==120
    total=matched_total=spot_total=fut_total=joint_total=complete_hours=0
    cover=[]
    counts=defaultdict(int)
    with natural.open("rb") as nf,matched.open("rb") as mf:
        check_header(nf,NAMES);check_header(mf,NAMES+EXTRA)
        for sym in SYMS:
            c,q,n=load(spot/f"{sym}.csv",300,False,True)
            valid=np.isfinite(c)
            missing=np.flatnonzero(~valid)
            assert set(missing.tolist())==gap_indices(pathlib.Path("results/C046/m01r/unavailable-ranges.csv"),sym)
            spot_total+=int(valid.sum())
            complete_hours+=int(valid.reshape(-1,12).all(axis=1).sum())
            gaps=np.concatenate(([0],np.cumsum(~valid,dtype=np.int64)))
            rv=np.full(len(c),np.nan)
            with np.errstate(invalid="ignore"):
                rv[1:]=np.square(np.log(c[1:]/c[:-1]))
            t,tq,tn=load(futures/f"{sym}-klines.csv",3600,True,True)
            m,_,_=load(futures/f"{sym}-markPriceKlines.csv",3600,True,False)
            x,_,_=load(futures/f"{sym}-indexPriceKlines.csv",3600,True,False)
            supports=np.stack([np.isfinite(v) for v in (t,m,x)])
            common=supports.all(axis=0)
            fut_total+=int(supports.sum());joint_total+=int(common.sum())
            for month,a,z in months():
                expected=parents[sym,month]
                got=tuple(int(v) for v in supports[:,a:z].sum(axis=1))+(int(common[a:z].sum()),)
                equal("monthly_futures_support",got,expected)
            for part,first,cutoff,expected_counts in PARTS:
                for h,expected_count in zip(HS,expected_counts):
                    origins=np.arange(first,cutoff-h*3600,3600,dtype=np.int64)
                    ii=(origins-START)//300
                    aa=ii-168*12-1
                    zz=ii+h*12
                    # The first training origin lacks the preceding 5m close.
                    in_grid=(aa>=0)&(zz<=len(c))
                    origins=origins[in_grid];ii=ii[in_grid];aa=aa[in_grid];zz=zz[in_grid]
                    eligible=(gaps[zz]-gaps[aa])==0
                    origins=origins[eligible];ii=ii[eligible]
                    equal("natural_group_count",len(ii),expected_count)
                    jj=(origins-START)//3600-1
                    included=common[jj]
                    k=int(included.sum())
                    missing_counts=(~supports[:,jj]).sum(axis=1).tolist()
                    cover.append([sym,part,h,len(ii),k,len(ii)-k,*missing_counts])
                    total+=len(ii);matched_total+=k;counts[part]+=len(ii)
                    for offset in range(0,len(ii),BATCH):
                        ix=ii[offset:offset+BATCH];os_=origins[offset:offset+BATCH];js=jj[offset:offset+BATCH]
                        parsed=[]
                        for i,o,j in zip(ix,os_,js):
                            raw=line(nf);r=raw.decode("ascii").split(",")
                            assert len(r)==len(NAMES)
                            equal("natural_key",r[:4],[sym,part,str(h),str(o)])
                            day=dt.datetime.fromtimestamp(int(o),tz=dt.timezone.utc)
                            equal("utc_calendar",exact(r[4:6]),[day.hour,day.weekday()])
                            parsed.append(r)
                            if common[j]:
                                mr=line(mf)
                                assert mr.startswith(raw+b","),"natural byte-copy mismatch"
                                e=mr[len(raw)+1:].decode("ascii").split(",")
                                assert len(e)==5
                                evidence["matched_exact_natural_copy"][0]+=1
                                refs=(math.log(t[j]/c[i-1]),math.log(m[j]/x[j]),math.log(m[j]/c[i-1]),tq[j])
                                for name,obs,ref in zip(EXTRA[:4],e[:4],refs):
                                    near(name,float(obs),ref)
                                equal(EXTRA[4],int(e[4]),int(tn[j]))
                        for window,(start,width) in enumerate([(ix-v*12,v*12) for v in HS]+[(ix,h*12)]):
                            ref=direct(c,q,n,rv,start,width)
                            pos=6+4*window
                            for j in range(4):
                                name=NAMES[pos+j]
                                if j==3:
                                    vals=[int(r[pos+j]) for r in parsed]
                                    assert all(0<=v<=MAX_U64 for v in vals)
                                    batch_exact(name,np.array(vals,dtype=np.uint64),ref[j])
                                else:
                                    batch_near(name,np.array([float(r[pos+j]) for r in parsed]),ref[j])
        assert nf.read(1)==b"" and mf.read(1)==b"","extra rows"
    assert (spot_total,complete_hours,fut_total,joint_total)==(1051412,87602,262488,87216)
    assert (2*(END-START)//300-spot_total,6*(END-START)//3600-fut_total)==(940,600)
    assert total==322528 and dict(counts)=={"train":252654,"development":69874}
    assert len(cover)==16
    with coverage.open("rb") as f:
        check_header(f,COV)
        for r in cover:
            equal("coverage_row",line(f),",".join(map(str,r)).encode("ascii"))
        assert f.read(1)==b""
    for name in NAMES[6:]:
        assert evidence[name][0]==total
    for name in EXTRA+["matched_exact_natural_copy"]:
        assert evidence[name][0]==matched_total
    assert evidence["natural_key"][0]==evidence["utc_calendar"][0]==total
    write(out/"replay.csv",["quantity","comparison_count","max_abs_discrepancy"],
          [(k,n,format(d,".17e")) for k,(n,d) in sorted(evidence.items())])
    write(out/"fingerprints.csv",["artifact","sha256"],
          [(name,fingerprint(p)) for name,p in (("natural.csv",natural),("matched.csv",matched),("coverage.csv",coverage))])
    print(f"PASS_C054_PANEL_REPLAY {total} {matched_total} 16 zero assessment")

if __name__=="__main__":
    main()
