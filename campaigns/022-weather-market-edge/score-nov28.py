#!/usr/bin/env python3
"""C022 fixed short-range guidance screen, causal matched market comparison."""
import csv,datetime as dt,math,sys
from pathlib import Path
from collections import defaultdict
CT=dt.timezone(dt.timedelta(hours=-6))
def at(d,h=0):return int(dt.datetime(2026,11,d,h,tzinfo=CT).timestamp())
CAL,TEST=at(20),at(23)
def read(p):
    with open(p,newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    assert rows,p
    with open(p,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def mean(a):return sum(a)/len(a)
def rounded(x):return math.floor(x+.5) if x>=0 else math.ceil(x-.5)
def solve(rows):
    n=len(rows[0][0]);a=[[0.]*(n+1) for _ in range(n)]
    for x,y in rows:
        for i in range(n):
            for j in range(n):a[i][j]+=x[i]*x[j]
            a[i][n]+=x[i]*y
    for i in range(1,n):a[i][i]+=5.
    for i in range(n):
        p=max(range(i,n),key=lambda j:abs(a[j][i]));a[i],a[p]=a[p],a[i]
        v=a[i][i];assert abs(v)>1e-10
        a[i]=[z/v for z in a[i]]
        for j in range(n):
            if i!=j:
                v=a[j][i];a[j]=[u-v*z for u,z in zip(a[j],a[i])]
    return [r[-1] for r in a]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def trend3(h,t):
    xs=[(r[0]-t)/3600 for r in h];ys=[r[2] for r in h]
    x,y=mean(xs),mean(ys)
    slope=sum((i-x)*(j-y) for i,j in zip(xs,ys))/sum((i-x)**2 for i in xs)
    return y-slope*x
def quant(a,q):return a[max(0,min(len(a)-1,math.ceil(q*len(a))-1))]
def main():
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    obs=defaultdict(dict)
    for r in read("results/C022/nov28-check/observations.csv"):
        c=r["city"];t=int(r["valid_utc_s"]);assert t not in obs[c]
        obs[c][t]=(int(r["published_utc_s"]),(int(r["kelvin_cent"])/100-273.15)*1.8+32,int(r["F_rounded"]))
    guide={}
    for f in sorted(root.glob("*/forecasts.csv")):
        for r in read(f):
            c=r["city"];t=int(r["target_utc_s"]);pub=int(r["archive_published_utc_s"])
            assert (c,t) not in guide and t-int(r["cycle_utc_s"])==10800
            assert int(r["available_at_cutoff"])==int(pub<=t-1800)
            guide[c,t]=(pub,float(r["forecast_f"]))
    assert len(guide)==1440
    cases=defaultdict(list);coverage=[]
    for c,s in sorted(obs.items()):
        for t in range(at(17),at(29),3600):
            cut=t-1800;reason="";g=guide[c,t]
            if t not in s:reason="missing_label"
            elif g[0]>cut:reason="late_guidance"
            h=sorted((v,p,x) for v,(p,x,y) in s.items() if v<t and p<=cut)[-3:]
            if not reason and (len(h)!=3 or any(h[i+1][0]-h[i][0]!=3600 for i in range(2))):reason="missing_history"
            if not reason and (t-86400 not in s or s[t-86400][0]>cut):reason="missing_daily"
            prev=guide.get((c,h[-1][0])) if h else None
            if not reason and (prev is None or prev[0]>cut):reason="missing_prior_guidance"
            partition="train" if t<CAL else "cal" if t<TEST else "exposed" if t<at(27) else "additional" if t<at(28) else "fresh"
            if not reason and partition=="train" and s[t][0]>CAL-1800:reason="late_train_label"
            if not reason and partition=="cal" and s[t][0]>TEST-1800:reason="late_cal_label"
            coverage.append(dict(city=c,target_utc_s=t,partition=partition,reason=reason or "eligible"))
            if reason:continue
            last=h[-1][2];f=g[1];err=last-prev[1];daily=s[t-86400][1];tr=trend3(h,t)
            pub=max(g[0],prev[0],s[t-86400][0],*(r[1] for r in h))
            assert pub<=cut
            phase=2*math.pi*((t//3600-6)%24)/24
            features=[1.,err/10,(last-f)/10,(tr-f)/10,(daily-f)/10,math.sin(phase),math.cos(phase)]
            cases[c].append(dict(t=t,part=partition,pub=pub,y=s[t][2],f=f,last=last,daily=daily,trend=tr,err=err,x=features))
    write(out/"coverage.csv",coverage)
    names=("persistence","daily","trend3","hrrr_raw","hrrr_bias","hrrr_recent_half","hrrr_recent_full","hrrr_ridge")
    physical=[];supports={};meta={};fit=[]
    for c,rows in sorted(cases.items()):
        tr=[r for r in rows if r["part"]=="train"];cal=[r for r in rows if r["part"]=="cal"]
        assert len(tr)>=48 and len(cal)>=48,(c,len(tr),len(cal))
        w=solve([(r["x"],(r["y"]-r["f"])/10) for r in tr])
        bias=mean([r["y"]-r["f"] for r in tr])
        fit.append(dict(city=c,train=len(tr),cal=len(cal),train_bias=bias,ridge_coefficients="|".join(map(str,w))))
        def points(r):
            return dict(zip(names,[r["last"],r["daily"],r["trend"],r["f"],r["f"]+bias,r["f"]+.5*r["err"],r["f"]+r["err"],r["f"]+10*dot(r["x"],w)]))
        residuals={n:[r["y"]-points(r)[n] for r in cal] for n in names}
        # Raw HRRR uses centered residuals (no mean bias correction); bias recipe
        # uses the frozen training bias and the same centered calibration shape.
        for n in ("hrrr_raw","hrrr_bias"):
            center=mean(residuals[n]);residuals[n]=[v-center for v in residuals[n]]
        for r in rows:
            if r["part"] not in ("exposed","additional","fresh"):continue
            meta[c,r["t"]]=r
            for n,p in points(r).items():
                a=sorted(rounded(p+e) for e in residuals[n]);supports[c,r["t"],n]=a
                y=r["y"];point=mean(a)
                crps=mean([abs(x-y) for x in a])-sum((2*i-len(a)+1)*x for i,x in enumerate(a))/len(a)**2
                physical.append(dict(city=c,partition=r["part"],target_utc_s=r["t"],latest_feature_pub=r["pub"],model=n,actual_f=y,point_f=point,mae_f=abs(point-y),crps_f=crps,covered80=int(quant(a,.1)<=y<=quant(a,.9))))
    write(out/"fit.csv",fit);write(out/"physical-predictions.csv",physical)
    pg=defaultdict(list)
    for r in physical:pg[r["partition"],r["city"],r["model"]].append(r)
    write(out/"physical-metrics.csv",[dict(partition=p,city=c,model=n,targets=len(a),mae_f=mean([r["mae_f"] for r in a]),crps_f=mean([r["crps_f"] for r in a]),coverage80=mean([r["covered80"] for r in a])) for (p,c,n),a in sorted(pg.items())])
    # Primary common cohort: guidance and all previously archived models.
    paths=[("fresh","results/C022/nov28-check/matching/matched-marks.csv","results/C022/nov28-check/zoo/market-probabilities.csv",9)]
    scores=[];matching=[]
    for partition,markpath,oldpath,expected in paths:
        old=defaultdict(list)
        for r in read(oldpath):old[r["contract"]].append(r)
        for m in read(markpath):
            if m["lead_minutes"]!="30":continue
            c=m["city"];t=int(m["target_utc_s"]);k=m["contract"];q=float(m["yes_mark"]);y=int(m["yes_outcome"])
            assert at(28)<=t<at(29)
            r=meta.get((c,t));prior=old.get(k,[])
            if r is None or len(prior)!=expected:
                matching.append(dict(partition=partition,contract=k,city=c,reason="guidance_or_prior_missing"));continue
            assert y==int(r["y"]>int(m["strike_f"]))
            assert all(z["city"]==c and int(z["target_utc_s"])==t and float(z["market_yes"])==q and int(z["outcome"])==y for z in prior)
            assert len({z["model"] for z in prior})==expected
            maxpub=max(r["pub"],*(int(z["latest_feature_pub"]) for z in prior))
            assert maxpub<=t-1800
            stamp=dt.datetime.fromisoformat(m["mark_time"]).timestamp()
            assert t-3600<=stamp<=t-1800
            known=maxpub<=stamp;age=t-1800-stamp
            matching.append(dict(partition=partition,contract=k,city=c,reason="matched" if known else "matched_features_after_mark"))
            predictions={"market":q}
            for n in names:
                a=supports[c,t,n];predictions["guidance_"+n]=mean([int(x>int(m["strike_f"])) for x in a])
            predictions.update({"zoo_"+z["model"]:float(z["yes_probability"]) for z in prior})
            for n,p in list(predictions.items()):
                if n!="market":
                    for weight in (.10,.25,.50):predictions[f"{n}_pool_{weight:.2f}"]=(1-weight)*q+weight*p
            for n,p in predictions.items():
                scores.append(dict(partition=partition,city=c,target_utc_s=t,contract=k,model=n,probability=p,outcome=y,market=q,mark_age_s=age,known_at_mark=int(known),brier=(p-y)**2,log_loss=-math.log(max(1e-6,p if y else 1-p))))
    write(out/"matching.csv",matching);write(out/"market-scores.csv",scores)
    ev=defaultdict(list)
    for r in scores:
        for filt,ok in (("cutoff",True),("known_at_mark",r["known_at_mark"]),("known_fresh15",r["known_at_mark"] and r["mark_age_s"]<=900)):
            if ok:ev[r["partition"],filt,r["city"],r["target_utc_s"],r["model"]].append(r)
    agg=defaultdict(list)
    for (p,f,c,t,n),a in ev.items():
        v=(len(a),mean([r["brier"] for r in a]),mean([r["log_loss"] for r in a]))
        for scope,key in (("all","all"),("city",c),("city_hour",f"{c}:{(t//3600-6)%24:02d}")):
            agg[p,f,scope,key,n].append(v)
    write(out/"market-metrics.csv",[dict(partition=p,filter=f,scope=s,key=k,model=n,events=len(a),contracts=sum(x[0] for x in a),brier=mean([x[1] for x in a]),log_loss=mean([x[2] for x in a])) for (p,f,s,k,n),a in sorted(agg.items())])
    print(f"physical rows={len(physical)} market contracts={sum(r['reason'].startswith('matched') for r in matching)} executable positions=0")

    # Freeze the two candidates from the previous checkpoint; do not reselect.
    chosen={"las_vegas":"zoo_daily_pool_0.50","san_francisco":"guidance_hrrr_bias_pool_0.25"}
    summary=[]
    for c,name in sorted(chosen.items()):
        for filt in ("cutoff","known_at_mark","known_fresh15","known_fresh5"):
            rows=[r for r in scores if r["city"]==c and r["model"]==name and (filt=="cutoff" or r["known_at_mark"] and (filt=="known_at_mark" or r["mark_age_s"]<=(900 if filt=="known_fresh15" else 300)))]
            groups=defaultdict(list)
            for r in rows:groups[r["target_utc_s"]].append(r)
            g=list(groups.values())
            if not g:
                summary.append(dict(city=c,model=name,filter=filt,events=0,contracts=0,market_brier="",candidate_brier="",market_log_loss="",candidate_log_loss="",signals=0,proxy_net=0));continue
            signals=[]
            for a in g:
                opts=[]
                for r in a:
                    p,q,y=r["probability"],r["market"],r["outcome"]
                    for side,prob,price,payout in (("YES",p,q,y),("NO",1-p,1-q,1-y)):
                        edge=prob-price-.02
                        if edge+1e-12>=.05:opts.append((edge,r["contract"],side,payout-price-.02))
                if opts:signals.append(sorted(opts,key=lambda x:(-x[0],x[1],x[2]))[0][-1])
            summary.append(dict(city=c,model=name,filter=filt,events=len(g),contracts=len(rows),
                market_brier=mean([mean([(r["market"]-r["outcome"])**2 for r in a]) for a in g]),
                candidate_brier=mean([mean([r["brier"] for r in a]) for a in g]),
                market_log_loss=mean([mean([-math.log(max(1e-6,r["market"] if r["outcome"] else 1-r["market"])) for r in a]) for a in g]),
                candidate_log_loss=mean([mean([r["log_loss"] for r in a]) for a in g]),signals=len(signals),proxy_net=sum(signals)))
    write(out/"frozen-candidates.csv",summary)

if __name__=="__main__":main()
