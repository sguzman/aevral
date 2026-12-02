#!/usr/bin/env python3
"""Offline structural validation and diagnostic physical scores, not causal replay."""
import csv,math,re,sys,statistics
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timedelta
src=Path("results/C023/operator-vintage-sample")
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(name,header,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
actual={r["operating_date"]:float(r["peak_mw"]) for r in read(Path("results/C023/physical-daily-corpus/daily.csv"))}
models={"A3","A6","E","E1","E2","E3","M","X"}
peaks=[];coverage=[];errors=[];pairs=defaultdict(dict)
for s in read(src/"sources.csv"):
    day=s["filename_date"];clock=s["filename_time"];issue=datetime.strptime(day,"%Y%m%d").date()
    rows=read(src/(day+"-"+clock+".csv"))
    assert len(rows)==1536
    by=defaultdict(dict);selected=defaultdict(dict);flags=Counter()
    for r in rows:
        target=datetime.strptime(r["DeliveryDate"],"%m/%d/%Y").date()
        h=int(r["HourEnding"].split(":")[0]);assert r["HourEnding"].endswith(":00") and 1<=h<=24
        assert r["DSTFlag"]=="N"
        model=r["Model"];assert model in models
        val=float(r["SystemTotal"]);zones=[float(r[k]) for k in ("Coast","East","FarWest","North","NorthCentral","SouthCentral","Southern","West")]
        assert all(math.isfinite(x) and x>=0 for x in zones+[val]) and abs(sum(zones)-val)<=.05
        assert h not in by[target,model];by[target,model][h]=val
        flag=r["InUseFlag"];assert flag in ("Y","N")
        if flag=="Y":
            assert h not in selected[target];selected[target][h]=(model,val);flags[model]+=1
    targets=sorted({k[0] for k in by})
    assert targets==[issue+timedelta(days=i) for i in range(8)]
    for target in targets:
        lead=(target-issue).days
        for model in sorted(models):
            rr=by[target,model];assert set(rr)==set(range(1,25))
            peak=max(rr.values())
            peaks.append([day,clock,target.isoformat(),lead,model,peak])
        rr=selected[target];assert set(rr)==set(range(1,25))
        peak=max(v[1] for v in rr.values());peaks.append([day,clock,target.isoformat(),lead,"selected",peak])
        pairs[day,target.isoformat()][clock[:4]]=tuple((m,tuple(by[target,m][h] for h in range(1,25))) for m in sorted(models))+(("selected",tuple(rr[h] for h in range(1,25))),)
    coverage.append([day,clock,len(rows),len(targets),sum(flags.values()),repr(dict(flags))])
# Prespecified separate lead/cycle diagnostics; same-day evening is excluded
# because it may follow realized peak. No model ranking as causal evidence.
for day,clock,target,lead,model,pred in peaks:
    if target in actual and (lead>=1 or clock[:4]=="0830"):
        errors.append([day,clock[:4],target,lead,model,pred,actual[target],pred-actual[target]])
summary=[]
groups=defaultdict(list)
for r in errors:groups[r[1],r[3],r[4]].append(r)
for (cycle,lead,model),rr in sorted(groups.items()):
    e=[r[-1] for r in rr];summary.append([cycle,lead,model,len(e),statistics.mean(map(abs,e)),math.sqrt(statistics.mean(x*x for x in e)),statistics.mean(e)])
write("coverage.csv",["filename_date","filename_time","rows","target_days","selected_rows","selected_model_counts"],coverage)
write("peaks.csv",["filename_date","filename_time","target_date","lead_days","model","peak_mw"],peaks)
write("errors.csv",["filename_date","clock_slot","target_date","lead_days","model","predicted_mw","display_peak_mw","error_mw"],errors)
write("summary.csv",["clock_slot","lead_days","model","n","mae_mw","rmse_mw","bias_mw"],summary)
write("cycle_parity.csv",["filename_date","target_date","identical_all_trajectories_and_selection"],[[d,t,int(v["0830"]==v["1830"])] for (d,t),v in sorted(pairs.items()) if set(v)=={"0830","1830"}])
assert len(coverage)==16 and len(peaks)==1152
print("Validated",len(coverage),"vintages,",len(peaks),"daily model peaks,",len(errors),"diagnostic comparisons; no certified publication timestamps or settlement labels.")
