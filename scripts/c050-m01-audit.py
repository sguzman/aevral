#!/usr/bin/env python3
"""C050 M01 independent SciPy/NumPy distribution replay; aggregate receipts only."""
import csv
import hashlib
import itertools
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy import stats

assert np.__version__ == "2.3.5" and scipy.__version__ == "1.17.0"
panel, predictions, calibration, synthetic, destination = map(Path, sys.argv[1:])
destination.mkdir(parents=True, exist_ok=True)
symbols = ("BTCUSDT", "ETHUSDT")
hours = (1, 6, 24, 168)
recipes = ("normal_static", "t5_static", "empirical_static", "normal_persistence",
           "normal_multiscale", "t5_multiscale", "empirical_multiscale")
grid = np.array([10,25,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,975,990])
levels = grid / 1000
train_counts = (32289,32214,31944,29880)
dev_counts = (8783,8778,8760,8616)
keys = list(itertools.product(symbols, hours))

def check(actual, expected, probability=False):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    err = np.abs(a-b)
    limit = 1e-8 if probability else 1e-10 + 1e-8*np.abs(b)
    if not np.all(err <= limit):
        raise AssertionError(f"numerical mismatch: max error {err.max()}, max excess {(err-limit).max()}")
    return float(err.max())

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

# Skip assessment before parsing any values; development labels never parsed.
groups = {(s,h,p): [] for s,h in keys for p in ("train","development")}
with panel.open(newline="") as f:
    reader = csv.DictReader(f)
    expected_header = ["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]
    expected_header += [f"past_{v}_{h}" for h in hours for v in ("return","rv","quote","trades")]
    expected_header += ["future_return","future_rv","future_quote","future_trades"]
    assert reader.fieldnames == expected_header
    for row in reader:
        part = row["partition"]
        if part == "assessment":
            continue
        s,h,o = row["symbol"],int(row["horizon_hours"]),int(row["origin_epoch"])
        assert part in ("train","development") and o % 3600 == 0
        start,end = (1578441600,1704067200) if part == "train" else (1704067200,1735689600)
        assert start <= o and o+h*3600 < end
        rv = [float(row[f"past_rv_{j}"]) for j in hours]
        assert all(np.isfinite(x) and x >= 0 for x in rv)
        y = float(row["future_return"]) if part == "train" else 0.0
        groups[s,h,part].append((o,*rv,y))

def arrays(s,h,part,n):
    a = np.array(groups.pop((s,h,part)), dtype=np.float64)
    assert a.shape == (n,6) and np.isfinite(a).all()
    assert (np.diff(a[:,0]) > 0).all()
    rv = a[:,1:5]
    sp = np.sqrt(np.maximum(rv[:,hours.index(h)],1e-12))
    sm = np.sqrt(np.maximum(np.sum(rv * (np.array([.5,.25,.15,.10])*h/np.array(hours)),axis=1),1e-12))
    return a[:,0].astype(np.int64), a[:,5], sp, sm

def empirical_probability(support, mu, scales):
    # Search threshold independently; check actual transformed boundary to preserve zero atoms.
    n = len(support)
    k = np.searchsorted(support, -mu/scales, side="right")
    left = (k > 0) & (mu+scales*support[np.maximum(k-1,0)] > 0)
    right = (k < n) & (mu+scales*support[np.minimum(k,n-1)] <= 0)
    for i in np.flatnonzero(left | right):
        k[i] = np.count_nonzero(mu+scales[i]*support <= 0)
    return (n-k)/n

summary, fits = [], []
total = 0
with predictions.open(newline="") as pf, calibration.open(newline="") as cf:
    reader = csv.reader(pf)
    assert next(reader) == ["symbol","horizon_hours","recipe","origin_epoch","location","scale","p_positive"]+[f"q{q:03}" for q in grid]
    cr = csv.reader(cf)
    assert next(cr) == ["symbol","horizon_hours","train_n","mu","sigma","a_p","a_m"]
    for s,h in keys:
        i = hours.index(h)
        _,y,sp,sm = arrays(s,h,"train",train_counts[i])
        origins,_,dp,dm = arrays(s,h,"development",dev_counts[i])
        mu = np.mean(y)
        sigma = np.std(y,ddof=0)
        ap = np.sqrt(np.mean(np.square((y-mu)/sp)))
        am = np.sqrt(np.mean(np.square((y-mu)/sm)))
        c = next(cr)
        assert c[:3] == [s,str(h),str(len(y))] and len(c)==7
        fit_error = check(np.array(c[3:],float),np.array([mu,sigma,ap,am]))
        fits.append((s,h,len(y),fit_error))
        ys = np.sort(y)
        rs = np.sort((y-mu)/sm)
        # Integer inverse-CDF definition, not interpolation.
        ranks = (grid*len(y)+999)//1000-1
        metrics = np.zeros((7,3))
        for start in range(0,len(origins),512):
            stop = min(start+512,len(origins))
            o = origins[start:stop]
            m = len(o)
            ps,ms = dp[start:stop],dm[start:stop]
            batch = []
            for origin in o:
                for recipe in recipes:
                    r = next(reader)
                    assert len(r)==30 and r[:4]==[s,str(h),recipe,str(origin)]
                    if recipe=="empirical_static":
                        assert r[4:6]==["",""]
                    else:
                        assert r[4] and r[5]
                    batch.append([float(x) if x else np.nan for x in r[4:]])
            a = np.asarray(batch).reshape(m,7,26)
            assert np.isfinite(a[:,:,2:]).all()
            assert ((a[:,:,2]>=0)&(a[:,:,2]<=1)).all()
            assert (np.diff(a[:,:,3:],axis=2)>=0).all()
            for j,recipe in enumerate(recipes):
                if j==2:
                    assert np.isnan(a[:,j,:2]).all()
                    prob=np.full(m,np.count_nonzero(ys>0)/len(ys))
                    q=np.broadcast_to(ys[ranks],(m,len(grid)))
                    par=0.
                elif j==6:
                    scale=ms
                    prob=empirical_probability(rs,mu,ms)
                    q=mu+ms[:,None]*rs[ranks]
                    par=check(a[:,j,:2],np.column_stack((np.full(m,mu),scale)))
                else:
                    sd=np.maximum(np.full(m,sigma) if j in (0,1) else ap*ps if j==3 else am*ms,1e-6)
                    dist=stats.t(df=5) if j in (1,5) else stats.norm
                    scale=sd*np.sqrt(3/5) if j in (1,5) else sd
                    prob=dist.sf(-mu/scale)
                    q=mu+scale[:,None]*dist.ppf(levels)
                    par=check(a[:,j,:2],np.column_stack((np.full(m,mu),scale)))
                if j!=2:
                    assert (a[:,j,1]>0).all()
                errs=[par,check(a[:,j,2],prob,True),check(a[:,j,3:],q)]
                metrics[j]=np.maximum(metrics[j],errs)
            total+=7*m
        for j,recipe in enumerate(recipes):
            summary.append((s,h,recipe,len(origins),len(origins)*len(grid),*metrics[j]))
    assert next(reader,None) is None and next(cr,None) is None
assert not groups and len(summary)==56 and len(fits)==8 and total==489118 and total*len(grid)==11249714

# Fixed synthetic CDF/density cases only. No observed outcomes.
syn_summary=[]
with synthetic.open(newline="") as f:
    reader=csv.reader(f)
    assert next(reader)==["family","z","scale","cdf","logpdf"]
    for family in ("normal","t5"):
        dist=stats.norm if family=="normal" else stats.t(df=5)
        ce,de=0.,0.
        for z,scale in itertools.product((-20.,-5.,-1.,0.,1.,5.,20.),(1e-6,.01,1.)):
            r=next(reader)
            assert len(r)==5 and r[0]==family and float(r[1])==z and float(r[2])==scale
            ce=max(ce,check(float(r[3]),dist.cdf(z),True))
            de=max(de,check(float(r[4]),dist.logpdf(z)-np.log(scale)))
        syn_summary.append((family,21,ce,de))
    assert next(reader,None) is None

def write(name,header,rows):
    with (destination/name).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
write("prediction-audit.csv",["symbol","horizon_hours","recipe","forecasts","quantiles","max_parameter_error","max_probability_error","max_quantile_error"],summary)
write("calibration-audit.csv",["symbol","horizon_hours","train_n","max_parameter_error"],fits)
write("synthetic-audit.csv",["family","cases","max_cdf_error","max_logpdf_error"],syn_summary)
write("fingerprints.csv",["artifact","sha256"],[(name,sha(path)) for name,path in [("panel",panel),("predictions",predictions),("calibration",calibration),("synthetic",synthetic)]])
gate="PASS_DIST_REPLAY 8 56 489118 11249714 42 zero assessment"
(destination/"gate.log").write_text(gate+"\n")
print(gate)
