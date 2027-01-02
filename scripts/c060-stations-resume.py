#!/usr/bin/env python3
import csv, datetime as dt, gzip, hashlib, io, json, urllib.request
from pathlib import Path
UTC = dt.timezone.utc
root = Path("results/C060/stations-final")
root.mkdir(parents=True, exist_ok=True)
with gzip.open("results/C060/stations-recovery/stations.json.gz", "rt") as f:
    report = json.load(f)
assert not report["passed"]
wanted = set()
for y in (2023,2024,2025):
    for m in range(1,13):
        for d in (1,4,8,12,16,20,24,28):
            origin = dt.datetime(y,m,d,12,tzinfo=UTC)
            for offset in (-12,-6,-1,0,*range(1,25)):
                wanted.add((origin+dt.timedelta(hours=offset)).isoformat())
error = None
try:
    for year in (2024,2025):
        site, sid = "KORD", "72530094846"
        assert f"{site}-{year}" not in report["coverage"]
        url = f"https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"Aevral-C060-research/1.0","Accept-Encoding":"identity"}), timeout=60) as r:
            assert r.status == 200
            raw = r.read(14680065)
        assert len(raw) <= 14680064, f"oversize {url}: {len(raw)}"
        report["ledger"].append({"url":url,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"retrieved_utc":dt.datetime.now(UTC).isoformat()})
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        assert reader.fieldnames and "STATION" in reader.fieldnames
        n = 0
        for row in reader:
            assert row["STATION"] == sid
            if row["REPORT_TYPE"] != "FM-15": continue
            tmp = row["TMP"].split(",")
            if len(tmp) != 2 or tmp[1] not in ("1","5") or tmp[0] == "+9999": continue
            try:
                when = dt.datetime.fromisoformat(row["DATE"]).replace(tzinfo=UTC)
                temp = int(tmp[0])/10
            except ValueError:
                continue
            if not -90 < temp < 65: continue
            hour = when.replace(minute=0,second=0,microsecond=0)
            if when > hour: hour += dt.timedelta(hours=1)
            key = hour.isoformat()
            if key not in wanted: continue
            prev = report["observations"][site].get(key)
            if prev is None or when.isoformat() > prev["time"]:
                report["observations"][site][key] = {"time":when.isoformat(),"c":temp,"quality":tmp[1]}
            n += 1
        report["coverage"][f"{site}-{year}"] = n
    assert len(report["coverage"]) == 6
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
report["passed"] = error is None
report["error"] = error
with gzip.open(root/"stations.json.gz","wt",encoding="utf-8") as f:
    json.dump(report,f,separators=(",",":"),allow_nan=False)
print(json.dumps({k:report[k] for k in ("passed","error","coverage")}))
raise SystemExit(0 if report["passed"] else 1)
