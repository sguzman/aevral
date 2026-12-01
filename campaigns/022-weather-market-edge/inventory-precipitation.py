#!/usr/bin/env python3
"""Discover WR/WS contracts; raw suffix and expiry retained, no inferred labels."""
import csv, re, sys
from pathlib import Path
from collections import defaultdict
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader();w.writerows(rows)
def main():
    src,out=map(Path,sys.argv[1:])
    data={};seen={};sides=defaultdict(dict);bad=set();pairs=[];prices=[]
    def identify(r):
        k=r["event_contract"];prefix=k.split("_",1)[0]
        return (k,prefix) if re.fullmatch(r"W[RS][A-Z0-9]{3}",prefix) else None
    def item(k,p,r):
        a=data.setdefault(k,dict(contract=k,product=p,expiration=r["expiration_date"],pair_count=0,price_rows=0))
        if a["expiration"]!=r["expiration_date"]:bad.add(k)
        return a
    for f in sorted((src/"pairs").glob("*.csv")):
        for r in read(f):
            ident=identify(r)
            if not ident:continue
            k,p=ident;a=item(k,p,r);pid=r["pair_id"]
            if pid in seen:
                if seen[pid]!=r:bad.add(k)
                continue
            seen[pid]=r;a["pair_count"]+=1;pairs.append(dict(archive=f.stem,**r))
    for f in sorted((src/"prices").glob("*.csv")):
        for r in read(f):
            ident=identify(r)
            if not ident:continue
            k,p=ident;a=item(k,p,r);a["price_rows"]+=1;prices.append(dict(archive=f.stem,**r))
            if r["settlement_price"] not in ("0.00","1.00"):continue
            s=r["subtype"];v=int(float(r["settlement_price"]))
            if s not in ("YES","NO") or sides[k].get(s,v)!=v:bad.add(k);continue
            sides[k][s]=v
    rows=[];agg=defaultdict(lambda:dict(contracts=0,binary_candidates=0,pairs=0,conflicts=0))
    for k,a in sorted(data.items()):
        s=sides[k];binary=k not in bad and set(s)=={"YES","NO"} and sum(s.values())==1
        r=dict(**a,yes_payout_candidate=s.get("YES",""),no_payout_candidate=s.get("NO",""),binary_candidate=int(binary),conflict=int(k in bad))
        rows.append(r);g=agg[a["product"]];g["contracts"]+=1;g["binary_candidates"]+=int(binary);g["pairs"]+=a["pair_count"];g["conflicts"]+=int(k in bad)
    write(out/"roster.csv",["contract","product","expiration","pair_count","price_rows","yes_payout_candidate","no_payout_candidate","binary_candidate","conflict"],rows)
    write(out/"products.csv",["product","contracts","binary_candidates","pairs","conflicts"],[dict(product=k,**v) for k,v in sorted(agg.items())])
    for name,a in [("candidate-pairs",pairs),("candidate-prices",prices)]:
        if a:write(out/(name+".csv"),list(a[0]),a)
    print("Discovery only:",len(rows),"contracts",len(agg),"products",sum(r["binary_candidate"] for r in rows),"binary candidates;",len(pairs),"pair rows. No verified weather labels or forecasts.")
if __name__=="__main__":main()
