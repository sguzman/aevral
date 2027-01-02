#!/usr/bin/env python3
"""Decode bounded HRRR pressure messages at two fixed station points."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import eccodes as ec

OUT = Path("results/C060/s01")
OUT.mkdir(parents=True, exist_ok=True)
inv = json.loads(Path("results/C060/s00/inventory.json").read_text())
assert inv["passed"]
sites = {"KSEA": (47.449, -122.309, 130), "KORD": (41.978, -87.905, 204)}
names = {"TMP": "t", "RH": "r", "UGRD": "u", "VGRD": "v", "HGT": "gh"}
rows = []
total = 0
error = None
try:
    for item in inv["ledger"]:
        if not any(day in item["url"] for day in ("20250115", "20250715")) or "f06." not in item["url"]:
            continue
        date = re.search(r"hrrr\.(\d{8})", item["url"]).group(1)
        valid = dt.datetime.strptime(date + "00", "%Y%m%d%H") + dt.timedelta(hours=6)
        url = item["url"].removesuffix(".idx")
        assert len(item["records"]) == 20
        for rec in item["records"]:
            start, end = rec["start"], rec["end"]
            assert end is not None and 0 < end - start + 1 <= 2000000
            assert total + end - start + 1 <= 80000000
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=40) as res:
                assert res.status == 206, res.status
                cr = res.headers.get("Content-Range", "")
                assert re.fullmatch(rf"bytes {start}-{end}/\d+", cr), cr
                raw = res.read(end - start + 2)
            total += len(raw)
            assert len(raw) == end - start + 1
            assert raw[:4] == b"GRIB" and raw[7] == 2 and raw[-4:] == b"7777"
            assert int.from_bytes(raw[8:16], "big") == len(raw)
            gid = ec.codes_new_from_message(raw)
            try:
                get = lambda k: ec.codes_get(gid, k)
                assert get("edition") == 2
                assert get("shortName") == names[rec["field"]], (rec, get("shortName"))
                assert get("typeOfLevel") == "isobaricInhPa"
                assert get("level") == rec["hpa"]
                assert get("dataDate") == int(date) and get("dataTime") == 0
                assert get("validityDate") == int(valid.strftime("%Y%m%d"))
                assert get("validityTime") == int(valid.strftime("%H%M"))
                row = {"date": date, "lead": 6, "field": rec["field"], "hpa": rec["hpa"],
                       "units": get("units"), "grid_type": get("gridType"),
                       "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "points": {}}
                if rec["field"] == "TMP":
                    assert row["units"] == "K"
                for site, (lat, lon, elevation) in sites.items():
                    near = ec.codes_grib_find_nearest(gid, lat, lon % 360, npoints=1)[0]
                    value = float(near["value"])
                    assert abs(value) < 1e8 and near["distance"] <= 5
                    row["points"][site] = {"value": value, "lat": float(near["lat"]),
                        "lon": float(near["lon"]), "distance_km": float(near["distance"]),
                        "approx_station_elevation_m": elevation}
                rows.append(row)
            finally:
                ec.codes_release(gid)
    assert len(rows) == 40
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
report = {"passed": error is None and len(rows) == 40, "messages": len(rows),
          "point_values": sum(len(r["points"]) for r in rows), "payload_bytes": total,
          "fits": 0, "historical_availability_certified": False, "error": error, "rows": rows}
(OUT / "decode.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
raise SystemExit(0 if report["passed"] else 1)
