#!/usr/bin/env python3
"""Bounded, index-only HRRR pressure inventory. No GRIB downloads."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import urllib.request

OUT = Path("results/C060/s00")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
DATES = ("20250115", "20250715", "20250415")
LEADS = (0, 6)
LIMIT = 2 * 1024 * 1024
LEVELS = (925, 850, 700, 500)
FIELDS = ("TMP", "RH", "UGRD", "VGRD", "HGT")
ledger = []
ok = True
for day in DATES:
    for lead in LEADS:
        url = f"{BASE}/hrrr.{day}/conus/hrrr.t00z.wrfprsf{lead:02d}.grib2.idx"
        row = {"url": url, "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                row["http_status"] = response.status
                raw = response.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise ValueError("index exceeds byte cap")
            row["bytes"] = len(raw)
            row["sha256"] = hashlib.sha256(raw).hexdigest()
            (OUT / f"{day}-00z-f{lead:02d}.idx").write_bytes(raw)
            lines = raw.decode("utf-8").splitlines()
            records = []
            for i, line in enumerate(lines):
                parts = line.split(":")
                if len(parts) < 5:
                    continue
                field, level = parts[3], parts[4]
                m = re.fullmatch(r"(925|850|700|500) mb", level)
                if field not in FIELDS or not m:
                    continue
                start = int(parts[1])
                end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else None
                if end is not None and end < start:
                    raise ValueError("non-increasing offsets")
                records.append({"field": field, "hpa": int(m.group(1)), "start": start, "end": end, "index_line": line})
            row["records"] = records
            found = {(r["field"], r["hpa"]) for r in records}
            row["missing"] = sorted([f"{f}:{p}" for f in FIELDS for p in LEVELS if (f, p) not in found])
            if row["missing"]:
                ok = False
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            ok = False
        ledger.append(row)
        if "error" in row:
            break
    if ledger and "error" in ledger[-1]:
        break
report = {"scope": "index-only", "expected_indexes": 6, "retrieved_indexes": sum("sha256" in r for r in ledger), "grib_payload_bytes": 0, "fits": 0, "passed": ok and len(ledger) == 6, "ledger": ledger}
(OUT / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "ledger"}))
raise SystemExit(0 if report["passed"] else 1)
