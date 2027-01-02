#!/usr/bin/env python3
import json
from pathlib import Path
from itertools import product

root = Path("results/C060/s01r")
v = json.loads((root / "volumes.json").read_text())
assert v["passed"] and v["messages"] == 42
rows = v["rows"]
expected = set(product(("20250115", "20250715"), ("TMP", "RH", "UGRD", "VGRD", "HGT"), (925, 850, 700, 500)))
actual = [(r["date"], r["field"], r["hpa"]) for r in rows if r["field"] != "PRES"]
assert len(actual) == len(set(actual)) == len(expected) and set(actual) == expected
assert len({r["grid"] for r in rows}) == 1
profiles = {}
counts = {}
for date in ("20250115", "20250715"):
    surface = [r for r in rows if r["date"] == date and r["field"] == "PRES"]
    assert len(surface) == 1 and surface[0]["units"] == "Pa"
    counts[date], profiles[date] = {}, {}
    for site in ("KSEA", "KORD"):
        pressure = surface[0]["patches"][site]["values_row_major"]
        assert len(pressure) == 25 and all(50000 < p < 110000 for p in pressure)
        counts[date][site], profiles[date][site] = {}, {}
        for level in (925, 850, 700, 500):
            mask = [level * 100 <= p for p in pressure]
            assert mask == v["above_ground_masks"][date][site][str(level)]
            counts[date][site][str(level)] = sum(mask)
            temp = next(r for r in rows if (r["date"], r["field"], r["hpa"]) == (date, "TMP", level))
            profiles[date][site][str(level)] = round(temp["patches"][site]["values_row_major"][12] - 273.15, 4)
        for row in rows:
            if row["date"] == date:
                assert len(row["patches"][site]["values_row_major"]) == 25
                assert row["patches"][site]["center_index"] == surface[0]["patches"][site]["center_index"]
assert {r["units"] for r in rows if r["field"] == "TMP"} == {"K"}
assert {r["wind_grid_relative"] for r in rows if r["field"] in ("UGRD", "VGRD")} == {1}
result = {"passed": True, "volume_cells": 2 * 2 * 4 * 25, "field_values": 2 * 2 * 4 * 25 * 5,
          "above_ground_counts": counts, "center_temperature_c": profiles,
          "payload_bytes": v["payload_bytes"], "wind_reference": "grid-relative",
          "historical_availability_certified": False, "forecast_skill_measured": False}
(root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
