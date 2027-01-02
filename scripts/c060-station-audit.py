#!/usr/bin/env python3
import datetime as dt, gzip, json
from pathlib import Path
UTC=dt.timezone.utc
root=Path("results/C060/stations-final")
with gzip.open(root/"stations.json.gz","rt") as f: data=json.load(f)
assert data["passed"] and len(data["coverage"])==6
out={"passed":True,"sites":{},"months":{}}
for site, obs in data["observations"].items():
    times=sorted(obs)
    for key, row in obs.items():
        hour=dt.datetime.fromisoformat(key)
        t=dt.datetime.fromisoformat(row["time"])
        assert hour-dt.timedelta(hours=1)<t<=hour and row["quality"] in ("1","5")
    out["sites"][site]={"first":times[0],"last":times[-1],"hours":len(times)}
for y in (2023,2024,2025):
    for m in range(1,13):
        counts={"KSEA":0,"KORD":0,"joint":0,"possible":8}
        for day in (1,4,8,12,16,20,24,28):
            origin=dt.datetime(y,m,day,12,tzinfo=UTC)
            keys=[(origin+dt.timedelta(hours=h)).isoformat() for h in (-12,-6,-1,0,*range(1,25))]
            valid=[]
            for site in ("KSEA","KORD"):
                ok=all(k in data["observations"][site] for k in keys)
                counts[site]+=int(ok)
                valid.append(ok)
            counts["joint"]+=int(all(valid))
        out["months"][f"{y}-{m:02d}"]=counts
out["years"]={str(y):{k:sum(v[k] for m,v in out["months"].items() if m.startswith(str(y))) for k in ("KSEA","KORD","joint","possible")} for y in (2023,2024,2025)}
(root/"coverage-audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out["years"]))
