#!/usr/bin/env python3
"""C061 fixed spatial summaries on the saved C060 volumes."""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location("c060","scripts/c060-model.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base_design=m.design
OUT=Path("results/C061")
ALPHAS=(10.,100.,1000.,10000.)

def summarize(values, pressure, level):
    v=np.array(values,dtype=float).reshape(5,5)
    mask=np.array(pressure,dtype=float).reshape(5,5)>=level*100
    others=mask.copy();others[2,2]=False
    mean=float(v[others].mean()-v[2,2]) if mask[2,2] and others.sum()>=8 else float("nan")
    xok=bool(mask[2,2] and mask[2,1] and mask[2,3])
    yok=bool(mask[2,2] and mask[1,2] and mask[3,2])
    dx=float((v[2,3]-v[2,1])/2) if xok else float("nan")
    dy=float((v[3,2]-v[1,2])/2) if yok else float("nan")
    return [mean,dx,dy], [float(others.sum()/24),float(xok),float(yok)]

def design(cycle,site,obs):
    result=base_design(cycle,site,obs)
    fields={(r["field"],r["level"]):r["patches"][site]["values"] for r in cycle["fields"]}
    pressure=fields["PRES",None]
    spatial=[];availability=[]
    for level in m.LEVELS:
        for field in m.FIELDS:
            features,flags=summarize(fields[field,level],pressure,level)
            spatial.extend(features)
        availability.extend(flags)
    result["E"]=result["D"]+spatial+availability
    return result
m.design=design

def fingerprint(data):
    h=hashlib.sha256()
    for site in m.SITES:
        for origin,x,y in data[site]:
            h.update(origin.encode())
            h.update(np.asarray(x["E"],dtype="<f8").tobytes())
            h.update(np.asarray(y,dtype="<f8").tobytes())
    return h.hexdigest()

def test():
    v=np.array([x+2*y for y in range(5) for x in range(5)])
    p=np.full(25,100000.)
    f,flags=summarize(v,p,850)
    assert np.allclose(f,[0,1,2]) and flags==[1,1,1]
    p[11]=70000
    f,flags=summarize(v,p,850)
    assert np.isnan(f[1]) and f[2]==2 and flags[1:]==[0,1]
    p[12]=70000
    f,flags=summarize(v,p,850)
    assert np.isnan(f).all() and flags[1:]==[0,0]
    print("Spatial geometry and mask tests passed")

def select():
    train=m.load((2023,));dev=m.load((2024,))
    old=json.loads(Path("results/C060/model/frozen.json").read_text())
    assert m.fingerprint(train)==old["train_sha256"] and m.fingerprint(dev)==old["dev_sha256"]
    candidates={};models={}
    for alpha in ALPHAS:
        scores=[];models[str(alpha)]={}
        for site in m.SITES:
            x,y=m.arrays(train[site],"E")
            model=m.fit(x,y,alpha)
            xd,yd=m.arrays(dev[site],"E")
            scores.append(float(np.abs(m.predict(model,xd)-yd).mean()))
            models[str(alpha)][site]=model
        candidates[str(alpha)]=float(np.mean(scores))
    chosen=min(ALPHAS,key=lambda a:(candidates[str(a)],-a))
    frozen={"train_sha256":fingerprint(train),"dev_sha256":fingerprint(dev),
            "c060_frozen_sha256":hashlib.sha256(Path("results/C060/model/frozen.json").read_bytes()).hexdigest(),
            "candidates":candidates,"alpha":chosen,"sites":models[str(chosen)],
            "counts":{str(y):{s:len(d[s]) for s in m.SITES} for y,d in ((2023,train),(2024,dev))}}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"frozen.json").write_text(json.dumps(frozen,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"candidates":candidates,"alpha":chosen,"counts":frozen["counts"]}))

def assess():
    raw=(OUT/"frozen.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(OUT/"frozen.sha256").read_text().split()[0]
    frozen=json.loads(raw)
    oldraw=Path("results/C060/model/frozen.json").read_bytes()
    assert hashlib.sha256(oldraw).hexdigest()==frozen["c060_frozen_sha256"]
    old=json.loads(oldraw)
    train=m.load((2023,))
    assert fingerprint(train)==frozen["train_sha256"]
    test=m.load((2025,))
    errors={};dates=None
    for site in m.SITES:
        rows=test[site]
        current=[r[0] for r in rows]
        if dates is None: dates=current
        else: assert dates==current
        errors[site]={}
        for name in ("B","D","E"):
            model=frozen["sites"][site] if name=="E" else old["models"][name]["sites"][site]
            x,y=m.arrays(rows,name)
            errors[site][name]=m.predict(model,x)-y
    report={"assessment":"exploratory reused 2025 January–August","counts":{s:len(test[s]) for s in m.SITES},
            "frozen_sha256":hashlib.sha256(raw).hexdigest(),"metrics":{},"contrasts":{}}
    for name in ("B","D","E"):
        e=np.stack([errors[s][name] for s in m.SITES])
        seasons={"DJF":("12","01","02"),"MAM":("03","04","05"),"JJA":("06","07","08"),"SON":("09","10","11")}
        report["metrics"][name]={"overall":m.metrics(e),"site":{s:m.metrics(errors[s][name]) for s in m.SITES},
          "lead":{str(h+1):m.metrics(e[:,:,h]) for h in range(24)},
          "season":{k:m.metrics(e[:,idx,:]) for k,months in seasons.items()
                     if (idx:=[i for i,d in enumerate(dates) if d[5:7] in months])}}
    months=sorted({d[:7] for d in dates})
    groups=[np.array([i for i,d in enumerate(dates) if d.startswith(month)]) for month in months]
    draws=np.random.default_rng(42).integers(0,len(groups),size=(2000,len(groups)))
    for oldname in ("B","D"):
        delta=np.mean([np.abs(errors[s]["E"])-np.abs(errors[s][oldname]) for s in m.SITES],axis=(0,2))
        sums=np.array([delta[g].sum() for g in groups]);n=np.array([len(g) for g in groups])
        boot=sums[draws].sum(axis=1)/n[draws].sum(axis=1)
        report["contrasts"]["E-"+oldname]={"mae_difference":float(delta.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"month_blocks":len(groups)}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"overall":{k:v["overall"] for k,v in report["metrics"].items()},"contrasts":report["contrasts"]}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("test","select","assess"))
    {"test":test,"select":select,"assess":assess}[p.parse_args().phase]()
