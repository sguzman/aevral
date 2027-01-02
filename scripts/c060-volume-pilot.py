#!/usr/bin/env python3
"""Extract two bounded HRRR 5x5x4 forecast volumes and surface masks."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import eccodes as ec

out = Path("results/C060/s01r")
out.mkdir(parents=True, exist_ok=True)
inventory = json.loads(Path("results/C060/s00/inventory.json").read_text())
sites = {"KSEA": (47.449, -122.309), "KORD": (41.978, -87.905)}
names = {"TMP": "t", "RH": "r", "UGRD": "u", "VGRD": "v", "HGT": "gh", "PRES": "sp"}
rows, indexes, total, error = [], [], 0, None

def surface_record(url):
    with urllib.request.urlopen(url + ".idx", timeout=30) as response:
        raw = response.read(2097153)
    assert len(raw) <= 2097152
    indexes.append({"url": url + ".idx", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    lines = raw.decode().splitlines()
    found = []
    for i, line in enumerate(lines):
        p = line.split(":")
        if len(p) >= 5 and p[3:5] == ["PRES", "surface"]:
            assert i + 1 < len(lines)
            found.append({"field": "PRES", "hpa": None, "start": int(p[1]),
                          "end": int(lines[i + 1].split(":")[1]) - 1})
    assert len(found) == 1
    return found[0]

try:
    for item in inventory["ledger"]:
        if "f06." not in item["url"] or not any(d in item["url"] for d in ("20250115", "20250715")):
            continue
        date = re.search(r"hrrr\.(\d{8})", item["url"]).group(1)
        valid = dt.datetime.strptime(date + "00", "%Y%m%d%H") + dt.timedelta(hours=6)
        pressure_url = item["url"].removesuffix(".idx")
        surface_url = pressure_url.replace("wrfprsf06", "wrfsfcf06")
        surface = surface_record(surface_url)
        for rec in [*item["records"], surface]:
            url = surface_url if rec["field"] == "PRES" else pressure_url
            start, end = rec["start"], rec["end"]
            assert end is not None and 0 < end - start + 1 <= 2000000
            assert total + end - start + 1 <= 84000000
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=40) as response:
                assert response.status == 206
                assert re.fullmatch(rf"bytes {start}-{end}/\d+", response.headers.get("Content-Range", ""))
                raw = response.read(end - start + 2)
            total += len(raw)
            assert len(raw) == end - start + 1 and raw[:4] == b"GRIB" and raw[7] == 2 and raw[-4:] == b"7777"
            gid = ec.codes_new_from_message(raw)
            try:
                get = lambda k: ec.codes_get(gid, k)
                assert get("shortName") == names[rec["field"]], (rec["field"], get("shortName"))
                assert get("dataDate") == int(date) and get("dataTime") == 0
                assert get("validityDate") == int(valid.strftime("%Y%m%d"))
                assert get("validityTime") == int(valid.strftime("%H%M"))
                if rec["field"] == "PRES":
                    assert get("typeOfLevel") == "surface" and get("units") == "Pa"
                else:
                    assert get("typeOfLevel") == "isobaricInhPa" and get("level") == rec["hpa"]
                assert get("jPointsAreConsecutive") == 0 and get("alternativeRowScanning") == 0
                nx, ny = int(get("Nx")), int(get("Ny"))
                grid = get("md5GridSection")
                vals = ec.codes_get_values(gid)
                assert len(vals) == nx * ny
                row = {"date": date, "field": rec["field"], "hpa": rec["hpa"], "units": get("units"),
                       "grid": grid, "nx": nx, "ny": ny, "sha256": hashlib.sha256(raw).hexdigest(),
                       "wind_grid_relative": int(get("uvRelativeToGrid")) if rec["field"] in ("UGRD", "VGRD") else None,
                       "patches": {}}
                for site, (lat, lon) in sites.items():
                    center = ec.codes_grib_find_nearest(gid, lat, lon % 360, npoints=1)[0]
                    index = int(center["index"])
                    j, i = divmod(index, nx)
                    assert 2 <= i < nx - 2 and 2 <= j < ny - 2 and center["distance"] <= 5
                    patch = []
                    for dj in range(-2, 3):
                        for di in range(-2, 3):
                            k = (j + dj) * nx + i + di
                            value = float(vals[k])
                            assert abs(value) < 1e8
                            patch.append(value)
                    row["patches"][site] = {"center_index": index, "center_lat": float(center["lat"]),
                         "center_lon": float(center["lon"]), "distance_km": float(center["distance"]), "values_row_major": patch}
                rows.append(row)
            finally:
                ec.codes_release(gid)
    assert len(rows) == 42 and len({r["grid"] for r in rows}) == 1
    masks = {}
    for date in ("20250115", "20250715"):
        surface = next(r for r in rows if r["date"] == date and r["field"] == "PRES")
        masks[date] = {}
        for site in sites:
            sp = surface["patches"][site]["values_row_major"]
            masks[date][site] = {str(p): [p * 100 <= x for x in sp] for p in (925, 850, 700, 500)}
            for row in rows:
                if row["date"] == date:
                    assert row["patches"][site]["center_index"] == surface["patches"][site]["center_index"]
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
    masks = {}
report = {"passed": error is None, "error": error, "messages": len(rows), "payload_bytes": total,
          "surface_indexes": indexes, "patch_shape": [4, 5, 5], "above_ground_masks": masks,
          "historical_availability_certified": False, "fits": 0, "rows": rows}
(out / "volumes.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "above_ground_masks")}))
raise SystemExit(0 if report["passed"] else 1)
