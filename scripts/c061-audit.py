#!/usr/bin/env python3
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location("spatial","scripts/c061-spatial.py")
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
m=s.m
root=Path("results/C061")
raw=(root/"frozen.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()==(root/"frozen.sha256").read_text().split()[0]
f=json.loads(raw); report=json.loads((root/"metrics.json").read_text())
oldraw=Path("results/C060/model/frozen.json").read_bytes()
assert hashlib.sha256(oldraw).hexdigest()==f["c060_frozen_sha256"]
old=json.loads(oldraw)
train,dev,test=(m.load((y,)) for y in (2023,2024,2025))
assert s.fingerprint(train)==f["train_sha256"] and s.fingerprint(dev)==f["dev_sha256"]
assert f["alpha"]==min(s.ALPHAS,key=lambda a:(f["candidates"][str(a)],-a))
errors={};res=[]
for site in m.SITES:
    model=f["sites"][site]; x,y=m.arrays(train[site],"E")
    mu=np.array(model["mu"]);scale=np.array(model["scale"])
    z=(np.where(np.isfinite(x),x,mu)-mu)/scale
    rhs=z.T@(y-np.array(model["ym"]))
    lhs=(z.T@z+f["alpha"]*np.eye(z.shape[1]))@np.array(model["beta"])
    err=float(np.linalg.norm(lhs-rhs)/max(1.,np.linalg.norm(rhs)))
    assert err<1e-9
    res.append(err)
    xd,yd=m.arrays(dev[site],"E")
    errors[site]={}
    for name in ("B","D","E"):
        model=f["sites"][site] if name=="E" else old["models"][name]["sites"][site]
        xt,yt=m.arrays(test[site],name)
        errors[site][name]=m.predict(model,xt)-yt
scores=[]
for site in m.SITES:
    x,y=m.arrays(dev[site],"E")
    scores.append(np.mean(np.abs(m.predict(f["sites"][site],x)-y)))
assert np.isclose(np.mean(scores),f["candidates"][str(f["alpha"])],atol=1e-10)
def check(e,metric):
    expected=[np.abs(e).sum()/e.size,np.sqrt((e*e).sum()/e.size),e.sum()/e.size]
    assert np.allclose(expected,[metric[k] for k in ("mae","rmse","bias")],rtol=1e-10,atol=1e-10)
dates=[r[0] for r in test[m.SITES[0]]]
seasons={"DJF":("12","01","02"),"MAM":("03","04","05"),"JJA":("06","07","08"),"SON":("09","10","11")}
for name,metrics in report["metrics"].items():
    e=np.stack([errors[site][name] for site in m.SITES])
    check(e,metrics["overall"])
    for i,site in enumerate(m.SITES): check(e[i],metrics["site"][site])
    for h in range(24): check(e[:,:,h],metrics["lead"][str(h+1)])
    for season,months in seasons.items():
        ids=[i for i,d in enumerate(dates) if d[5:7] in months]
        if ids: check(e[:,ids,:],metrics["season"][season])
months=sorted({d[:7] for d in dates})
draws=np.random.default_rng(42).integers(0,len(months),size=(2000,len(months)))
for key,v in report["contrasts"].items():
    new,oldname=key.split("-")
    delta=np.mean([np.abs(errors[site][new])-np.abs(errors[site][oldname]) for site in m.SITES],axis=(0,2))
    assert np.isclose(delta.mean(),v["mae_difference"],atol=1e-10)
    blocks=[delta[[i for i,d in enumerate(dates) if d.startswith(month)]] for month in months]
    samples=[sum(blocks[i].sum() for i in draw)/sum(len(blocks[i]) for i in draw) for draw in draws]
    assert np.allclose(np.quantile(samples,[.025,.975]),v["ci95"],atol=1e-10)
result={"passed":True,"selected_site_models":len(res),"max_relative_residual":max(res),
        "metric_sets":len(report["metrics"]),"paired_contrasts":len(report["contrasts"])}
(root/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
