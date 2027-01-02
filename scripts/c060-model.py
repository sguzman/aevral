#!/usr/bin/env python3
"""C060 frozen chronological ridge comparisons. No network access."""
import argparse, datetime as dt, gzip, hashlib, json, math
from pathlib import Path
import numpy as np

ROOT=Path("results/C060")
SITES=("KSEA","KORD")
LEVELS=(925,850,700,500)
FIELDS=("TMP","RH","UGRD","VGRD","HGT")
RECIPES=("A","B","C","D")
ALPHAS=(1.,10.,100.)
UTC=dt.timezone.utc

def design(cycle, site, obs):
    origin=dt.datetime.fromisoformat(cycle["origin"])
    hist=[obs[(origin-dt.timedelta(hours=h)).isoformat()]["c"] for h in (0,1,6,12)]
    angle=2*math.pi*(origin.timetuple().tm_yday-1)/365.2425
    a=hist+[math.sin(angle),math.cos(angle)]
    fields={(r["field"],r["level"]):r for r in cycle["fields"]}
    patch=lambda f,l: fields[f,l]["patches"][site]["values"]
    surface=patch("2TMP",None)
    sp=patch("PRES",None)
    b=[surface[12]-273.15,float(np.mean(surface))-273.15,sp[12]/100]
    column=[]
    for level in LEVELS:
        above=level*100<=sp[12]
        column.extend([patch(field,level)[12] if above else float("nan") for field in FIELDS])
        column.append(float(above))
    return {"A":a,"B":a+b,"C":a+column,"D":a+b+column}

def load(years):
    with gzip.open(ROOT/"stations-final/stations.json.gz","rt") as f: stations=json.load(f)
    assert stations["passed"]
    obs=stations["observations"]
    result={s:[] for s in SITES}
    for year in years:
        for month in range(1,13):
            path=ROOT/f"corpus/{year}-{month:02d}"
            for line in (path/"EVIDENCE.sha256").read_text().splitlines():
                digest,name=line.split(None,1)
                assert hashlib.sha256((path/name).read_bytes()).hexdigest()==digest
            with gzip.open(path/"shard.json.gz","rt") as f: shard=json.load(f)
            assert shard["passed"] and len(shard["cycles"])==8
            for cycle in shard["cycles"]:
                origin=dt.datetime.fromisoformat(cycle["origin"])
                keys=[(origin+dt.timedelta(hours=h)).isoformat() for h in (-12,-6,-1,0,*range(1,25))]
                if not all(k in obs[s] for s in SITES for k in keys): continue
                for site in SITES:
                    x=design(cycle,site,obs[site])
                    y=[obs[site][(origin+dt.timedelta(hours=h)).isoformat()]["c"] for h in range(1,25)]
                    result[site].append((cycle["origin"],x,y))
    return result

def arrays(rows,recipe):
    return np.array([r[1][recipe] for r in rows],dtype=float),np.array([r[2] for r in rows],dtype=float)

def fit(x,y,alpha):
    # Masked values use the training mean only. An entirely masked feature is constant zero.
    finite=np.isfinite(x)
    count=finite.sum(axis=0)
    mu=np.divide(np.where(finite,x,0).sum(axis=0),count,out=np.zeros(x.shape[1]),where=count>0)
    filled=np.where(finite,x,mu)
    scale=filled.std(axis=0)
    scale[scale<1e-12]=1
    z=(filled-mu)/scale
    ym=y.mean(axis=0)
    beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-ym))
    return {"mu":mu.tolist(),"scale":scale.tolist(),"ym":ym.tolist(),"beta":beta.tolist()}

def predict(model,x):
    mu=np.array(model["mu"]); scale=np.array(model["scale"])
    z=(np.where(np.isfinite(x),x,mu)-mu)/scale
    return z@np.array(model["beta"])+np.array(model["ym"])

def fingerprint(data):
    h=hashlib.sha256()
    for site in SITES:
        for origin,x,y in data[site]:
            h.update(origin.encode());h.update(np.asarray(y,dtype="<f8").tobytes())
            for recipe in RECIPES: h.update(np.asarray(x[recipe],dtype="<f8").tobytes())
    return h.hexdigest()

def select():
    train,dev=load((2023,)),load((2024,))
    candidates={}
    models={}
    for recipe in RECIPES:
        candidates[recipe]={}
        fitted={}
        for alpha in ALPHAS:
            errors=[]; fitted[str(alpha)]={}
            for site in SITES:
                x,y=arrays(train[site],recipe)
                model=fit(x,y,alpha)
                xd,yd=arrays(dev[site],recipe)
                errors.append(float(np.abs(predict(model,xd)-yd).mean()))
                fitted[str(alpha)][site]=model
            candidates[recipe][str(alpha)]=float(np.mean(errors))
        chosen=min(ALPHAS,key=lambda a:(candidates[recipe][str(a)],a))
        models[recipe]={"alpha":chosen,"sites":fitted[str(chosen)]}
    frozen={"train_sha256":fingerprint(train),"dev_sha256":fingerprint(dev),
            "counts":{str(y):{s:len(d[s]) for s in SITES} for y,d in ((2023,train),(2024,dev))},
            "candidates":candidates,"models":models}
    out=ROOT/"model";out.mkdir(parents=True,exist_ok=True)
    (out/"frozen.json").write_text(json.dumps(frozen,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"counts":frozen["counts"],"candidates":candidates,
                      "selected":{r:models[r]["alpha"] for r in RECIPES}}))

def metrics(e):
    return {"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt(np.square(e).mean())),"bias":float(e.mean())}

def assess():
    root=ROOT/"model"
    raw=(root/"frozen.json").read_bytes()
    frozen=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==(root/"frozen.sha256").read_text().split()[0]
    train=load((2023,))
    assert fingerprint(train)==frozen["train_sha256"]
    test=load((2025,))
    errors={}; origins={}
    for site in SITES:
        rows=test[site];origins[site]=[r[0] for r in rows]
        _,y=arrays(rows,"A")
        errors[site]={}
        for recipe in RECIPES:
            x,_=arrays(rows,recipe)
            errors[site][recipe]=predict(frozen["models"][recipe]["sites"][site],x)-y
        last=np.array([r[1]["A"][0] for r in rows])[:,None]
        errors[site]["persistence"]=last-y
        # Fixed seasonal daily climatology, fitted to 2023 only.
        xtr,ytr=arrays(train[site],"A")
        xt=np.array([r[1]["A"] for r in rows])
        clim=fit(xtr[:,-2:],ytr,1.)
        errors[site]["climatology"]=predict(clim,xt[:,-2:])-y
    assert origins[SITES[0]]==origins[SITES[1]]
    dates=origins[SITES[0]]
    names=(*RECIPES,"persistence","climatology")
    report={"assessment":"2025 retrospective, January–August only","frozen_sha256":hashlib.sha256(raw).hexdigest(),
            "counts":{s:len(origins[s]) for s in SITES},"metrics":{},"contrasts":{}}
    for name in names:
        e=np.stack([errors[s][name] for s in SITES])
        bymonth={}
        for i,date in enumerate(dates):
            m=date[5:7];bymonth.setdefault(m,[]).append(i)
        seasons={"DJF":("12","01","02"),"MAM":("03","04","05"),"JJA":("06","07","08"),"SON":("09","10","11")}
        report["metrics"][name]={"overall":metrics(e),"site":{s:metrics(errors[s][name]) for s in SITES},
          "lead":{str(h+1):metrics(e[:,:,h]) for h in range(24)},
          "season":{season:metrics(e[:,idx,:]) for season,months in seasons.items()
                     if (idx:=[i for m in months for i in bymonth.get(m,[])])}}
    rng=np.random.default_rng(42)
    months=sorted({d[:7] for d in dates})
    groups=[np.array([i for i,d in enumerate(dates) if d.startswith(m)]) for m in months]
    draws=rng.integers(0,len(groups),size=(2000,len(groups)))
    for new,old in (("B","A"),("C","A"),("D","B"),("D","C"),("D","A")):
        delta=np.mean([np.abs(errors[s][new])-np.abs(errors[s][old]) for s in SITES],axis=0).mean(axis=1)
        sums=np.array([delta[g].sum() for g in groups]);n=np.array([len(g) for g in groups])
        boot=sums[draws].sum(axis=1)/n[draws].sum(axis=1)
        report["contrasts"][new+"-"+old]={"mae_difference":float(delta.mean()),
            "ci95":np.quantile(boot,[.025,.975]).tolist(),"month_blocks":len(groups)}
    out=ROOT/"assessment";out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"counts":report["counts"],"overall":{k:v["overall"] for k,v in report["metrics"].items()},
                      "contrasts":report["contrasts"]}))

def selftest():
    x=np.array([[1.,float("nan")],[2.,4.],[3.,6.]])
    y=np.array([[2.,1.],[4.,1.],[6.,1.]])
    m=fit(x,y,1.)
    assert np.all(np.isfinite(predict(m,np.array([[4.,float("nan")]]))))
    assert m["mu"]==[2.,5.] and np.allclose(predict(m,x)[:,1],1.)
    assert np.allclose(predict(m,x),predict(m,x.copy()))
    print("C060 synthetic ridge tests passed")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("test","select","assess"))
    phase=p.parse_args().phase
    {"test":selftest,"select":select,"assess":assess}[phase]()
