#!/usr/bin/env python3
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path
import urllib.request

out = Path("results/C060/stations-recovery")
out.mkdir(parents=True, exist_ok=True)
ledger, observations, coverage = [], {}, {}
error = None
UTC = dt.timezone.utc
sites = {"KSEA": "72793024233", "KORD": "72530094846"}
days = (1,4,8,12,16,20,24,28)
wanted = set()
for y in (2023,2024,2025):
    for m in range(1,13):
        for d in days:
            origin = dt.datetime(y,m,d,12,tzinfo=UTC)
            for offset in (-12,-6,-1,0,*range(1,25)):
                wanted.add((origin+dt.timedelta(hours=offset)).isoformat())

def fetch(url, limit):
    req = urllib.request.Request(url, headers={"User-Agent": "Aevral-C060-research/1.0", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as r:
        assert r.status == 200
        data = r.read(limit+1)
    assert len(data) <= limit
    ledger.append({"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                   "retrieved_utc": dt.datetime.now(UTC).isoformat()})
    return data

try:
    meta = fetch("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv", 4194304)
    inventory = list(csv.DictReader(io.StringIO(meta.decode("utf-8-sig"))))
    identities = {}
    for site, sid in sites.items():
        matches = [r for r in inventory if r["USAF"].strip()+r["WBAN"].strip() == sid and r["ICAO"].strip() == site]
        assert matches, (site, sid)
        identities[site] = matches
    for site, sid in sites.items():
        observations[site] = {}
        for year in (2023,2024,2025):
            raw = fetch(f"https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv", 8388608)
            n = 0
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            assert reader.fieldnames and "STATION" in reader.fieldnames, repr(raw[:200])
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
                prev = observations[site].get(key)
                if prev is None or when.isoformat() > prev["time"]:
                    observations[site][key] = {"time": when.isoformat(), "c": temp, "quality": tmp[1]}
                n += 1
            coverage[f"{site}-{year}"] = n
    assert all(observations[s] for s in sites)
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
report = {"passed": error is None, "error": error, "ledger": ledger, "identities": locals().get("identities", {}),
          "coverage": coverage, "observations": observations, "wanted_hours": len(wanted)}
with gzip.open(out/"stations.json.gz", "wt", encoding="utf-8") as f:
    json.dump(report, f, separators=(",", ":"), allow_nan=False)
print(json.dumps({k: report[k] for k in ("passed","error","coverage","wanted_hours")}))
raise SystemExit(0 if report["passed"] else 1)
