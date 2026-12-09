"""Freeze monthly experimental keys without fitting or inspecting target magnitudes."""
import csv,hashlib,json,pathlib,sys
from collections import Counter,defaultdict
from datetime import datetime,timezone
from decimal import Decimal
from zoneinfo import ZoneInfo
base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def mi(s):
    y,m=map(int,s[:7].split("-"));assert 1<=m<=12;return 12*y+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def utc(i):return datetime(i//12,i%12+1,1,tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc).isoformat()
targets={}
with (base/"candidate-targets.csv").open() as f:
    for r in csv.DictReader(f):
        k=(r["target"],mi(r["reference_month"]));assert k not in targets
        targets[k]=(r["status"],r["conservative_available_et_date"])
assert len(targets)==674
series=defaultdict(set)
with (base/"vintage-panel.csv").open() as f:
    for r in csv.DictReader(f):
        v=mi(r["vintage_month"]);t=mi(r["reference_month"])
        assert t<v and r["conservative_available_et_date"]==fmt(v+1)+"-01"
        k=(r["series"],v);assert t not in series[k];series[k].add(t)
assert sum(map(len,series.values()))==491790
counts=Counter();exclusions=Counter();rows=[]
for target in ("PCPI_SA_FIRST_VINTAGE_MOM","PCPIX_SA_FIRST_VINTAGE_MOM"):
    name=target.split("_")[0]
    for o in range(mi("2000-01"),mi("2026-10")+1):
        partition="train" if o<mi("2012-01") else "development" if o<mi("2019-01") else "gap" if o<mi("2021-01") else "assessment"
        fold=("D1" if o<mi("2015-01") else "D2" if o<mi("2017-01") else "D3") if partition=="development" else ""
        known=series.get((name,o-1),set())
        mask="".join("1" if t in known and t-1 in known else "0" for t in range(o-2,o-14,-1))
        for h in (1,3,6,12,24):
            t=o+h-1;k=(target,h,partition)
            status,available=targets.get((target,t),("outside_archive",""))
            if status!="matched":exclusions[k+(status,)]+=1;continue
            assert available==fmt(t+2)+"-01" and mi(available)>o
            if "1" not in mask:exclusions[k+("no_lag_support",)]+=1;continue
            if partition=="development":assert mi(available)<=mi("2021-01")
            rows.append((target,utc(o),fmt(o),h,fmt(t),available,fmt(o-1),partition,fold,mask))
            counts[k]+=1
assert len(rows)==len({(r[0],r[1],r[3]) for r in rows})
def write(name,header,records):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(records)
write("monthly-cohort.csv",["target","origin_utc","origin_et_month","horizon","reference_month","target_available_et_date","source_vintage","partition","development_fold","lag_mask_newest_first"],rows)
write("coverage.csv",["target","horizon","partition","eligible_origins"],[(*k,n) for k,n in sorted(counts.items())])
write("exclusions.csv",["target","horizon","partition","reason","origins"],[(*k,n) for k,n in sorted(exclusions.items())])
# Enumerate maximum available training rows at each fold start; the actual fit
# must independently enforce the same eligibility at its issue time.
fits=[]
for target in ("PCPI_SA_FIRST_VINTAGE_MOM","PCPIX_SA_FIRST_VINTAGE_MOM"):
    for h in (1,3,6,12,24):
        for cutoff in ("2012-01","2015-01","2017-01","2021-01"):
            n=sum(r[0]==target and r[3]==h and r[2]<cutoff and mi(r[5])<=mi(cutoff) and r[7]!="assessment" for r in rows)
            fits.append((target,h,cutoff,n))
write("fit-eligibility.csv",["target","horizon","cutoff_et_month","maximum_matured_training_rows"],fits)
(out/"summary.json").write_text(json.dumps({"rows":len(rows),"targets":2,"horizons":[1,3,6,12,24],"counts_by_partition":dict(Counter(r[7] for r in rows)),"no_model_fits":True},indent=2)+"\n")
print(f"PASS {len(rows)} unique monthly cohort keys, no scores or fits")
