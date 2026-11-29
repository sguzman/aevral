#!/usr/bin/env python3
"""Exploratory all-hour C022 transaction-mark screen; no executable quotes."""
import argparse
import csv
import datetime as dt
import math
import re
from collections import defaultdict
from pathlib import Path
import carousel

CITIES = {"LAS":"las_vegas","LAX":"los_angeles","MIA":"miami",
          "LGA":"new_york_city","SFO":"san_francisco"}
CT = dt.timezone(dt.timedelta(hours=-6))  # fixed November 2026 cohort only
LEADS = (15,30,60,120)
DATES = set(range(23,27))
PAIR_FIELDS = "pair_id,event_contract,expiration_date,quantity,yes_price,no_price,pair_time".split(",")
PRICE_FIELDS = "event_contract,subtype,expiration_date,date,start_price,high_price,low_price,end_price,settlement_price,pair_quantity,open_interest,vwap".split(",")

def read(path, fields=None):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"unexpected schema: {path}")
        return list(reader)

def write(path, fields, rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def ns(s):
    m=re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(-06:00)",s)
    if not m: raise ValueError(f"unexpected CT timestamp {s}")
    return int(dt.datetime.fromisoformat(m[1]+m[3]).timestamp())*10**9+int((m[2] or "").ljust(9,"0"))

def identity(row):
    m=re.fullmatch(r"HRU(LAS|LAX|MIA|LGA|SFO)_112([3-6])26(\d\d)_(-?\d+)",row["event_contract"])
    if not m: return None
    city,day,hour,strike=CITIES[m[1]],20+int(m[2]),int(m[3]),int(m[4])
    if hour not in range(24): raise ValueError("bad contract hour")
    t=int(dt.datetime(2026,11,day,hour,tzinfo=CT).timestamp())
    if ns(row["expiration_date"])!=t*10**9: raise ValueError("contract expiry mismatch")
    return city,day,hour,strike,t

def mean(xs): return sum(xs)/len(xs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--observations",required=True)
    p.add_argument("--pairs-dir",required=True)
    p.add_argument("--prices-dir",required=True)
    p.add_argument("--reference-marks",required=True)
    p.add_argument("--reference-outcomes",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    obs=defaultdict(list)
    labels={}
    for r in read(a.observations):
        city=r["city"];t=int(r["valid_utc_s"]);pub=int(r["published_utc_s"]);y=int(r["F_rounded"])
        if (city,t) in labels: raise ValueError("duplicate observation")
        labels[city,t]=y
        obs[city].append((t,pub,y))
    for rows in obs.values(): rows.sort()
    roster={};seen={};marks={};late=[];rawpairs=[]
    for path in sorted(Path(a.pairs_dir).glob("*.csv")):
        for r in read(path,PAIR_FIELDS):
            ident=identity(r)
            if ident is None: continue
            pid=r["pair_id"];contract=r["event_contract"]
            if pid in seen:
                if seen[pid]!=r: raise ValueError("conflicting pair id")
                continue
            seen[pid]=r
            roster[contract]=ident
            rawpairs.append(r)
            stamp=ns(r["pair_time"]);target=ident[-1]*10**9
            if stamp>target-60*10**9:
                late.append(r);continue
            yes,no=float(r["yes_price"]),float(r["no_price"])
            if not(0<=yes<=1 and 0<=no<=1 and abs(yes+no-1)<1e-9 and int(r["quantity"])>0):
                raise ValueError("pair economics")
            for lead in LEADS:
                cutoff=target-lead*60*10**9
                if cutoff-1800*10**9<=stamp<=cutoff:
                    key=(contract,lead)
                    if key not in marks or (stamp,pid)>marks[key][0]:
                        marks[key]=((stamp,pid),r)
    payouts={};rawprices=[]
    for path in sorted(Path(a.prices_dir).glob("*.csv")):
        for r in read(path,PRICE_FIELDS):
            contract=r["event_contract"]
            if contract not in roster: continue
            city,day,hour,strike,t=roster[contract]
            # Daily archive business date may roll at 16 CT. Only accept
            # expiry-day or next-day final payouts, never prices as predictors.
            expiry_date=dt.date(2026,11,day)
            archive_date=dt.datetime.strptime(path.stem.removeprefix("prices-"),"%Y%m%d").date()
            if archive_date not in (expiry_date,expiry_date+dt.timedelta(days=1)): continue
            if r["date"]!=archive_date.isoformat(): continue
            if identity(r)!=roster[contract]: raise ValueError("payout expiry mismatch")
            if r["subtype"] not in ("YES","NO"): raise ValueError("bad payout side")
            if r["settlement_price"] not in ("0.00","1.00"): continue
            key=(contract,r["subtype"]);val=int(float(r["settlement_price"]))
            if key in payouts and payouts[key]!=val: raise ValueError("conflicting payout")
            payouts[key]=val;rawprices.append({**r,"archive_date":archive_date.isoformat()})
    write(out/"source-pairs.csv",PAIR_FIELDS,rawpairs)
    write(out/"source-payouts.csv",PRICE_FIELDS+["archive_date"],rawprices)
    write(out/"post-close-pairs.csv",PAIR_FIELDS,late)
    coverage=defaultdict(lambda: defaultdict(int)); valid={}
    for k,(city,day,hour,strike,t) in roster.items():
        g=coverage[city,hour]
        g["observed_contracts"]+=1
        if (city,t) not in labels:
            g["missing_temperature"]+=1;continue
        if (k,"YES") not in payouts or (k,"NO") not in payouts:
            g["missing_payout"]+=1;continue
        y=int(labels[city,t]>strike)
        if payouts[k,"YES"]!=y or payouts[k,"NO"]!=1-y:
            g["payout_mismatch"]+=1;continue
        valid[k]=y;g["verified_contracts"]+=1
    matched=[]
    for (contract,lead),(_,r) in sorted(marks.items()):
        if contract not in valid: continue
        city,day,hour,strike,t=roster[contract]
        matched.append(dict(contract=contract,city=city,day=day,hour_ct=hour,target_utc_s=t,
                            strike_f=strike,lead_minutes=lead,mark_time=r["pair_time"],
                            yes_mark=r["yes_price"],no_mark=r["no_price"],pair_id=r["pair_id"],
                            resolution_f=labels[city,t],yes_outcome=valid[contract]))
    fields="contract city day hour_ct target_utc_s strike_f lead_minutes mark_time yes_mark no_mark pair_id resolution_f yes_outcome".split()
    write(out/"matched-marks.csv",fields,matched)
    # Independently compare all prior fixed-hour marks/outcomes on overlapping dates.
    ref_marks={(r["contract"],int(r["lead_minutes"])):r["pair_id"]
               for r in read(a.reference_marks) if 23<=dt.datetime.fromtimestamp(int(r["target_utc_s"]),CT).day<=26}
    got={(r["contract"],r["lead_minutes"]):r["pair_id"] for r in matched if r["hour_ct"]==13}
    if got!=ref_marks: raise ValueError(f"13CT mark parity mismatch: {len(got)} vs {len(ref_marks)}")
    ref_out={r["contract"]:int(r["yes_outcome"]) for r in read(a.reference_outcomes)
             if 23<=dt.datetime.fromtimestamp(int(r["target_utc_s"]),CT).day<=26}
    got_out={k:y for k,y in valid.items() if roster[k][2]==13}
    if got_out!=ref_out: raise ValueError("13CT payout parity mismatch")
    covrows=[]
    for city in sorted(CITIES.values()):
        for hour in range(24):
            for lead in LEADS:
                sub=[r for r in matched if r["city"]==city and r["hour_ct"]==hour and r["lead_minutes"]==lead]
                covrows.append(dict(city=city,hour_ct=hour,lead_minutes=lead,
                    **{k:coverage[city,hour][k] for k in ("observed_contracts","verified_contracts","missing_temperature","missing_payout","payout_mismatch")},
                    fresh_marks=len(sub),matched_dates=len({r["day"] for r in sub})))
    write(out/"coverage.csv",list(covrows[0]),covrows)
    # Same physical recipe as hourly-screen.mjs; 30-minute primary only.
    probabilities={}
    for hour in range(24):
        cases=[]
        for city in sorted(CITIES.values()):
            for day in range(17,27):
                t=int(dt.datetime(2026,11,day,hour,tzinfo=CT).timestamp())
                rows=[(v,y) for v,pub,y in obs[city] if v<t and pub<=t-1800]
                if len(rows)<6 or (city,t) not in labels: raise ValueError("incomplete cohort")
                point={"persistence":rows[-1][1],"trend3":carousel.fit_line(rows[-3:],t),
                       "trend6":carousel.fit_line(rows[-6:],t)}
                cases.append((city,day,t,labels[city,t],point))
        for model in carousel.MODELS:
            train=[y-pt[model] for c,d,t,y,pt in cases if d<=19]
            cal=[y-pt[model] for c,d,t,y,pt in cases if 20<=d<=22]
            for variant in ("base","calibrated"):
                offset=0 if variant=="base" else mean(cal)-mean(train)
                for city,day,t,y,pt in cases:
                    if day<23: continue
                    probabilities[city,t,model+"_"+variant]=carousel.empirical_distribution(pt[model],train,offset)
    scored=[];groups=defaultdict(list)
    for r in matched:
        if r["lead_minutes"]!=30: continue
        city,t,strike,y=r["city"],r["target_utc_s"],r["strike_f"],r["yes_outcome"]
        market=float(r["yes_mark"])
        preds={"market":market}
        for model in carousel.MODELS:
            for variant in ("base","calibrated"):
                name=model+"_"+variant
                prob=carousel.market_probability(probabilities[city,t,name],strike)
                preds[name]=prob
                for w in (.10,.25,.50): preds[f"{name}_pool_{w:.2f}"]=(1-w)*market+w*prob
        for name,prob in preds.items():
            b=(prob-y)**2;ll=-math.log(max(1e-6,prob if y else 1-prob))
            scored.append(dict(contract=r["contract"],city=city,hour_ct=r["hour_ct"],day=r["day"],
                model=name,probability=prob,outcome=y,brier=b,log_loss=ll))
            for scope,key in (("all","all"),("city",city),("city_hour",f"{city}:{r['hour_ct']:02d}")):
                groups[scope,key,name,city,t].append((b,ll))
    aggregate=defaultdict(list)
    for (scope,key,name,city,t),vals in groups.items():
        aggregate[scope,key,name].append((len(vals),mean([v[0] for v in vals]),mean([v[1] for v in vals])))
    metrics=[dict(scope=s,key=k,model=m,events=len(v),contracts=sum(x[0] for x in v),
                  brier=f"{mean([x[1] for x in v]):.8f}",log_loss=f"{mean([x[2] for x in v]):.8f}")
             for (s,k,m),v in sorted(aggregate.items())]
    if not metrics: raise ValueError("empty score cohort")
    write(out/"market-scores.csv",list(scored[0]),scored)
    write(out/"market-metrics.csv",list(metrics[0]),metrics)
    print(f"roster={len(roster)} verified={len(valid)} late={len(late)} marks={len(matched)} primary={sum(r['lead_minutes']==30 for r in matched)} 13CT parity={len(got)} marks/{len(got_out)} outcomes; executable positions=0")

if __name__=="__main__":
    main()
