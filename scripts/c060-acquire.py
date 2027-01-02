#!/usr/bin/env python3
"""C060 monthly bounded HRRR and IEM extraction. Run once per frozen shard."""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
import eccodes as ec

p = argparse.ArgumentParser()
p.add_argument("month", help="YYYY-MM")
p.add_argument("out")
a = p.parse_args()
month = dt.datetime.strptime(a.month, "%Y-%m").replace(tzinfo=dt.timezone.utc)
assert month.year in (2023, 2024, 2025)
nxt = (month.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sites = {"KSEA": (47.449, -122.309, "SEA", "WA_ASOS"),
         "KORD": (41.978, -87.905, "ORD", "IL_ASOS")}
names = {"TMP": "t", "RH": "r", "UGRD": "u", "VGRD": "v", "HGT": "gh", "PRES": "sp", "2TMP": "2t"}
levels = (925, 850, 700, 500)
ledger, cycles, observations = [], [], {}
http_bytes = 0
error = None

def read(url, limit, byte_range=None):
    global http_bytes
    headers = {"Accept-Encoding": "identity", "User-Agent": "Aevral-C060-research/1.0"}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as r:
        if byte_range:
            lo, hi = byte_range
            assert r.status == 206 and re.fullmatch(rf"bytes {lo}-{hi}/\d+", r.headers.get("Content-Range", ""))
        else:
            assert r.status == 200
        raw = r.read(limit + 1)
    assert len(raw) <= limit
    http_bytes += len(raw)
    assert http_bytes <= 160000000
    return raw

def index(url, wanted):
    raw = read(url + ".idx", 2097152)
    ledger.append({"url": url + ".idx", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    lines = raw.decode().splitlines()
    result = {}
    for i, line in enumerate(lines):
        f = line.split(":")
        if len(f) < 5 or (f[3], f[4]) not in wanted:
            continue
        assert i + 1 < len(lines)
        key = wanted[(f[3], f[4])]
        assert key not in result
        result[key] = (int(f[1]), int(lines[i+1].split(":")[1])-1)
    assert set(result) == set(wanted.values())
    return result

def extract(url, span, field, level, date):
    lo, hi = span
    assert 0 < hi-lo+1 <= 2000000
    raw = read(url, hi-lo+1, span)
    assert len(raw) == hi-lo+1 and raw[:4] == b"GRIB" and raw[7] == 2 and raw[-4:] == b"7777"
    gid = ec.codes_new_from_message(raw)
    try:
        get = lambda k: ec.codes_get(gid, k)
        assert get("shortName") == names[field], (field, get("shortName"))
        assert get("dataDate") == int(date) and get("dataTime") == 0
        assert get("validityDate") == int(date) and get("validityTime") == 600
        if field in ("PRES", "2TMP"):
            assert get("typeOfLevel") == ("surface" if field == "PRES" else "heightAboveGround")
            if field == "2TMP": assert get("level") == 2 and get("units") == "K"
            else: assert get("units") == "Pa"
        else:
            assert get("typeOfLevel") == "isobaricInhPa" and get("level") == level
        assert get("jPointsAreConsecutive") == 0 and get("alternativeRowScanning") == 0
        nx, ny = int(get("Nx")), int(get("Ny"))
        grid = get("md5GridSection")
        vals = ec.codes_get_values(gid)
        assert len(vals) == nx*ny
        patches = {}
        for site, (lat, lon, _, _) in sites.items():
            near = ec.codes_grib_find_nearest(gid, lat, lon % 360, npoints=1)[0]
            j, i = divmod(int(near["index"]), nx)
            assert 2 <= i < nx-2 and 2 <= j < ny-2 and near["distance"] <= 5
            patch = [float(vals[(j+dj)*nx+i+di]) for dj in range(-2,3) for di in range(-2,3)]
            assert all(abs(x) < 1e8 for x in patch)
            patches[site] = {"index": int(near["index"]), "lat": float(near["lat"]),
                             "lon": float(near["lon"]), "values": patch}
        return {"field": field, "level": level, "units": get("units"), "grid": grid,
                "wind_grid_relative": int(get("uvRelativeToGrid")) if field in ("UGRD","VGRD") else None,
                "sha256": hashlib.sha256(raw).hexdigest(), "patches": patches}
    finally:
        ec.codes_release(gid)

try:
    for site, (_, _, station, network) in sites.items():
        end = nxt + dt.timedelta(days=1)
        query = urllib.parse.urlencode({"network": network, "station": station, "data": "tmpf",
            "tz": "Etc/UTC", "format": "onlycomma", "latlon": "no", "elev": "no", "missing": "M",
            "trace": "T", "direct": "no", "report_type": "3",
            "year1": month.year, "month1": month.month, "day1": 1,
            "year2": end.year, "month2": end.month, "day2": end.day})
        url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?" + query
        raw = read(url, 8388608)
        ledger.append({"url": url, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        records = {}
        for row in csv.DictReader(io.StringIO(raw.decode())):
            if row.get("station") != station or row.get("tmpf") in (None, "", "M"):
                continue
            try:
                when = dt.datetime.strptime(row["valid"].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
                temp = (float(row["tmpf"])-32)*5/9
            except (ValueError, KeyError):
                continue
            if not -90 < temp < 65: continue
            hour = when.replace(minute=0, second=0, microsecond=0)
            if when > hour: hour += dt.timedelta(hours=1)
            key = hour.isoformat()
            if key not in records or when.isoformat() > records[key]["time"]:
                records[key] = {"time": when.isoformat(), "c": temp}
        assert records
        observations[site] = records
    pressure_wanted = {(f, f"{lev} mb"): (f, lev) for f in ("TMP","RH","UGRD","VGRD","HGT") for lev in levels}
    surface_wanted = {("PRES", "surface"): ("PRES", None), ("TMP", "2 m above ground"): ("2TMP", None)}
    for day in (1,4,8,12,16,20,24,28):
        date = month.replace(day=day).strftime("%Y%m%d")
        base = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{date}/conus/hrrr.t00z."
        pu, su = base+"wrfprsf06.grib2", base+"wrfsfcf06.grib2"
        pi, si = index(pu, pressure_wanted), index(su, surface_wanted)
        fields = []
        for url, spans in ((pu, pi), (su, si)):
            for (field, level), span in spans.items():
                fields.append(extract(url, span, field, level, date))
        assert len(fields) == 22 and len({f["grid"] for f in fields}) == 1
        for site in sites:
            assert len({f["patches"][site]["index"] for f in fields}) == 1
        origin = month.replace(day=day, hour=12)
        cycles.append({"date": date, "origin": origin.isoformat(), "fields": fields})
        print(date, len(fields), http_bytes, flush=True)
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
report = {"month": a.month, "passed": error is None and len(cycles)==8, "error": error,
          "http_bytes": http_bytes, "ledger": ledger, "cycles": cycles, "observations": observations}
with gzip.open(out / "shard.json.gz", "wt", encoding="utf-8") as f:
    json.dump(report, f, separators=(",", ":"), allow_nan=False)
print(json.dumps({k: report[k] for k in ("month","passed","error","http_bytes")}), flush=True)
raise SystemExit(0 if report["passed"] else 1)
