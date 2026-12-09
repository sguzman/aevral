"""Final C026 score and independent correction replay; no model fitting.
All models on a track use the same target keys. Bootstrap resamples shared
nonempty Monday-start UTC origin-week blocks across cities, 2000 seed42.
"""
import collections as C,csv,datetime as dt,itertools,math,pathlib,random,sys
root=pathlib.Path("results/C026");base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
sites=("KSEA","KORD")
recipes={"raw":("HRRR","GFS","mean"),"dense-hourly":("LAV",),"dense-native":("LAV","NBS","mean")}
controls=("incumbent","ridge","persistence","daily")
models={t:controls+tuple(f"{m}:{a}" for m in ms for a in ("direct","bias","ridge")) for t,ms in recipes.items()}
epoch=dt.datetime(2000,1,1,tzinfo=dt.timezone.utc)
def rows(p):
    with open(p,newline="") as f:yield from csv.DictReader(f)
def finite(x):
    v=float(x);assert math.isfinite(v);return v
def near(a,b):assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9),(a,b)
def features(o,h,p,last):
    t=o+60*h;hour=math.tau*(t%1440)/1440;year=math.tau*t/(365.2425*1440)
    return (1,h/24,p/20,last/20,(p-last)/20,math.sin(hour),math.cos(hour),math.sin(year),math.cos(year))
def output(name,header,data):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
def acc():return [0,0.,0.,0.]
metrics=C.defaultdict(acc);blocks=C.defaultdict(acc);coverage=C.Counter();replayed=0
def add(a,e):a[0]+=1;a[1]+=abs(e);a[2]+=e*e;a[3]+=e
for site in sites:
    d=base/site
    obs={}
    for r in rows(d/"controls.csv"):
        assert r["station"]==site
        k=int(r["origin"]),int(r["horizon"])
        assert k not in obs
        obs[k]=tuple(finite(r[c]) for c in ("target_c","last_c","daily_c","incumbent_c","ridge_c"))
    keys={int(r["origin_minutes_since_2000"]) for r in rows(root/"f02-station-keys"/f"{site}.csv") if r["partition"]=="assessment"}
    assert len(obs)==24*len(keys) and all(o in keys and 1<=h<=24 for o,h in obs)
    params=C.defaultdict(dict)
    for r in rows(root/"f04-dev"/site/"parameters.csv"):
        assert r["station"]==site
        t,m,a,j=r["track"],r["model"],r["algorithm"],int(r["index"])
        assert m in recipes[t] and a in ("bias","ridge") and j not in params[t,m,a]
        params[t,m,a][j]=finite(r["coefficient"])
    assert len(params)==14 and all(set(v)==set(range(24 if k[2]=="bias" else 9)) for k,v in params.items())
    # Reconstructed exact source join is hashed by the workflow against inference input.
    ref={}
    for r in rows(d/"input.csv"):
        assert r["partition"]=="assessment"
        t,m,o,h=r["track"],r["model"],int(r["origin"]),int(r["horizon"])
        assert m in recipes[t] and (t,m,o,h) not in ref
        p,last,y=map(finite,(r["forecast_c"],r["last_c"],r["target_c"]))
        near(last,obs[o,h][1]);near(y,obs[o,h][0])
        ref[t,m,o,h]=p
    joined=C.defaultdict(dict)
    for r in rows(d/"predictions.csv"):
        assert r["station"]==site
        t,m,o,h=r["track"],r["model"],int(r["origin"]),int(r["horizon"])
        y,last,*_=obs[o,h];p=ref.pop((t,m,o,h))
        near(y,finite(r["target_c"]));near(p,finite(r["forecast_c"]))
        b=p+params[t,m,"bias"][h-1];w=params[t,m,"ridge"];z=p+math.fsum(w[j]*x for j,x in enumerate(features(o,h,p,last)))
        near(b,finite(r["bias_c"]));near(z,finite(r["ridge_c"]))
        for a,v in (("direct",p),("bias",b),("ridge",z)):
            assert f"{m}:{a}" not in joined[t,o,h]
            joined[t,o,h][f"{m}:{a}"]=v
        replayed+=1
    assert not ref
    expected=set()
    for track in recipes:
        for r in rows(root/"f02-cohort"/(track+".csv")):
            if r["station"]==site and r["partition"]=="assessment":
                k=track,int(r["origin"]),int(r["horizon"]);assert k not in expected;expected.add(k)
    assert set(joined)==expected
    for (t,o,h),pred in sorted(joined.items()):
        y,last,daily,inc,ridge=obs[o,h]
        pred.update(incumbent=inc,ridge=ridge,persistence=last,daily=daily)
        assert set(pred)==set(models[t])
        month=(epoch+dt.timedelta(minutes=o+60*h)).strftime("%Y-%m")
        block=(o//1440+5)//7 # epoch Saturday, align origin weeks to Monday
        coverage[site,t]+=1
        for m,p in pred.items():
            e=p-y
            for dim,label in (("all","all"),("lead",str(h)),("month",month)):
                add(metrics[t,site,dim,label,m],e)
            add(blocks[t,site,block,m],e)
assert dict(coverage)=={("KSEA","raw"):648,("KORD","raw"):648,("KSEA","dense-hourly"):156360,("KORD","dense-hourly"):153480,("KSEA","dense-native"):52162,("KORD","dense-native"):51202}
def values(a):
    n,x,q,b=a;return n,x/n,math.sqrt(q/n),b/n
records=[]
for (t,s,d,l,m),a in sorted(metrics.items()):records.append((t,s,d,l,m,*values(a)))
for t,d,l,m in sorted({(t,d,l,m) for t,s,d,l,m in metrics}):
    a,b=(metrics.get((t,s,d,l,m)) for s in sites)
    if a and b:
        n,x,q,e=values(a);nn,xx,qq,ee=values(b)
        records.append((t,"equal-city",d,l,m,n+nn,(x+xx)/2,math.sqrt((q*q+qq*qq)/2),(e+ee)/2))
output("metrics.csv",("track","station","dimension","label","model","targets","mae","rmse","bias"),records)
output("coverage.csv",("station","track","targets"),[(s,t,n) for (s,t),n in sorted(coverage.items())])
# Shared block draws preserve pairing across models and cross-site weather timing.
# Equal-city score is recomputed with each site's resampled denominator.
intervals=[]
for t,ms in models.items():
    weeks=sorted({b for tt,s,b,m in blocks if tt==t})
    cell={(s,b,m):blocks.get((t,s,b,m),(0,0.,0.,0.)) for s in sites for b in weeks for m in ms}
    rng=random.Random(42);draws=[];attempts=0
    while len(draws)<2000:
        attempts+=1;assert attempts<2100
        mult=C.Counter(rng.choices(weeks,k=len(weeks)))
        den={s:sum(n*cell[s,b,ms[0]][0] for b,n in mult.items()) for s in sites}
        if not all(den.values()):continue
        draws.append([sum(sum(n*cell[s,b,m][1] for b,n in mult.items())/den[s] for s in sites)/2 for m in ms])
    for i,j in itertools.combinations(range(len(ms)),2):
        a,b=ms[i],ms[j]
        point=sum(values(metrics[t,s,"all","all",a])[1]-values(metrics[t,s,"all","all",b])[1] for s in sites)/2
        ds=sorted(r[i]-r[j] for r in draws)
        # Linear-interpolated percentile CI, nominal 95%, no multiplicity adjustment.
        def quant(p):
            k=p*(len(ds)-1);i=int(k);return ds[i]+(k-i)*(ds[min(i+1,len(ds)-1)]-ds[i])
        intervals.append((t,a,b,len(weeks),len(draws),attempts,point,quant(.025),quant(.975)))
output("paired-bootstrap.csv",("track","model_a","model_b","weeks","replicates","attempts","mae_a_minus_b","ci95_low","ci95_high"),intervals)
print(f"PASS {sum(coverage.values())} matched targets; {replayed} NOAA rows; {2*replayed} corrected predictions replayed; {len(intervals)} paired intervals; zero fits")
