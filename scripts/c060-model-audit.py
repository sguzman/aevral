#!/usr/bin/env python3
import importlib.util, json, hashlib
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location("c060", "scripts/c060-model.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path("results/C060")
frozen=json.loads((root/"model/frozen.json").read_text())
assert hashlib.sha256((root/"model/frozen.json").read_bytes()).hexdigest()==(root/"model/frozen.sha256").read_text().split()[0]
train,dev,test=(m.load((y,)) for y in (2023,2024,2025))
assert m.fingerprint(train)==frozen["train_sha256"] and m.fingerprint(dev)==frozen["dev_sha256"]
report=json.loads((root/"assessment/metrics.json").read_text())
residuals=[]; errors={}
for site in m.SITES:
    errors[site]={}
    for recipe in m.RECIPES:
        chosen=frozen["models"][recipe]
        alpha=chosen["alpha"]
        assert alpha==min(m.ALPHAS,key=lambda a:(frozen["candidates"][recipe][str(a)],a))
        model=chosen["sites"][site]
        x,y=m.arrays(train[site],recipe)
        mu=np.array(model["mu"]);scale=np.array(model["scale"]);beta=np.array(model["beta"]);ym=np.array(model["ym"])
        z=(np.where(np.isfinite(x),x,mu)-mu)/scale
        lhs=(z.T@z+alpha*np.eye(z.shape[1]))@beta
        rhs=z.T@(y-ym)
        residual=float(np.linalg.norm(lhs-rhs)/max(1.,np.linalg.norm(rhs)))
        assert residual<1e-9
        residuals.append(residual)
        xt,yt=m.arrays(test[site],recipe)
        errors[site][recipe]=m.predict(model,xt)-yt
    _,yt=m.arrays(test[site],"A")
    errors[site]["persistence"]=np.array([r[1]["A"][0] for r in test[site]])[:,None]-yt
    x,y=m.arrays(train[site],"A");xt,_=m.arrays(test[site],"A")
    climate=m.fit(x[:,-2:],y,1.)
    errors[site]["climatology"]=m.predict(climate,xt[:,-2:])-yt
for recipe,chosen in frozen["models"].items():
    vals=[]
    for site in m.SITES:
        x,y=m.arrays(dev[site],recipe)
        vals.append(np.mean(np.abs(m.predict(chosen["sites"][site],x)-y)))
    assert np.isclose(np.mean(vals),frozen["candidates"][recipe][str(chosen["alpha"])],atol=1e-10)
def check(e,metric):
    expected=(np.sum(np.abs(e))/e.size,np.sqrt(np.sum(e*e)/e.size),np.sum(e)/e.size)
    assert np.allclose(expected,[metric[k] for k in ("mae","rmse","bias")],rtol=1e-10,atol=1e-10)
dates=[r[0] for r in test[m.SITES[0]]]
season={"DJF":("12","01","02"),"MAM":("03","04","05"),"JJA":("06","07","08"),"SON":("09","10","11")}
for recipe,metrics in report["metrics"].items():
    e=np.stack([errors[s][recipe] for s in m.SITES])
    check(e,metrics["overall"])
    for i,s in enumerate(m.SITES): check(e[i],metrics["site"][s])
    for h in range(24): check(e[:,:,h],metrics["lead"][str(h+1)])
    for name,months in season.items():
        idx=[i for i,d in enumerate(dates) if d[5:7] in months]
        if idx: check(e[:,idx,:],metrics["season"][name])
months=sorted({d[:7] for d in dates})
rng=np.random.default_rng(42)
draws=rng.integers(0,len(months),size=(2000,len(months)))
for key,contrast in report["contrasts"].items():
    new,old=key.split("-")
    diff=np.mean([np.abs(errors[s][new])-np.abs(errors[s][old]) for s in m.SITES],axis=(0,2))
    assert np.isclose(diff.mean(),contrast["mae_difference"],atol=1e-10)
    blocks=[diff[[i for i,d in enumerate(dates) if d.startswith(month)]] for month in months]
    samples=np.array([sum(blocks[i].sum() for i in draw)/sum(len(blocks[i]) for i in draw) for draw in draws])
    assert np.allclose(np.quantile(samples,[.025,.975]),contrast["ci95"],atol=1e-10)
result={"passed":True,"normal_equation_max_relative_residual":max(residuals),"models_checked":len(residuals),
        "metrics_checked":len(report["metrics"]),"contrasts_checked":len(report["contrasts"])}
(root/"assessment/audit.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
