"""Acquisition only. Read frozen historical regional windows from a pinned snapshot."""
import csv
import os
import datetime as dt
import hashlib
import json
import pathlib
import time
import icechunk
import numpy as np
import zarr

ROOT = pathlib.Path("results/C025")
chunk = int(os.environ["TIME_CHUNK"])
manifest = list(csv.DictReader(pathlib.Path("campaigns/025-spatial-grid/S02-chunks.csv").open()))
assert len(manifest) == 21
row = next(r for r in manifest if int(r["time_chunk"]) == chunk)
OUT = ROOT / f"s02/chunk-{chunk}"
OUT.mkdir(parents=True, exist_ok=True)
meta = json.loads((ROOT / "s00/array-metadata/metadata.json").read_text())
axes = json.loads((ROOT / "s01/geometry/axes.json").read_text())
assert axes["snapshot"] == meta["snapshot"] == "YBMX9CKDV6H1J1J40JG0"
sites = list(csv.DictReader((ROOT / "s01/geometry/grid.csv").open()))
assert [s["station"] for s in sites] == ["KSEA", "KORD"]
repo = icechunk.Repository.open(icechunk.http_storage(meta["url"]))
session = repo.readonly_session(snapshot_id=meta["snapshot"])
assert str(session.snapshot_id) == meta["snapshot"]
root = zarr.open_group(store=session.store, mode="r")
variables = {
    "temperature_2m": ("degree_Celsius", -90, 65),
    "dew_point_temperature_2m": ("degree_Celsius", -100, 65),
    "pressure_reduced_to_mean_sea_level": ("Pa", 80000, 115000),
    "wind_u_10m": ("m s-1", -100, 100),
    "wind_v_10m": ("m s-1", -100, 100),
    "total_cloud_cover_atmosphere": ("percent", 0, 100),
}
rows = []
for variable, (unit, lower, upper) in variables.items():
    a = root[variable]
    assert a.shape == (106813, 1059, 1799)
    assert a.chunks == (2160, 45, 45)
    assert a.attrs["units"] == unit
    lo, hi = int(row["index_start"]), int(row["index_end_exclusive"])
    first, last = int(row["epoch_start"]), int(row["epoch_end_exclusive"])
    assert 0 <= lo < hi <= a.shape[0]
    assert lo // 2160 == (hi-1) // 2160 == chunk
    assert hi-lo == int(row["hours"])
    assert first == axes["time_first"] + 3600*lo and last == axes["time_first"] + 3600*hi
    for s in sites:
        iy, ix = int(s["iy"]), int(s["ix"])
        key = f'{variable}-{s["station"]}-chunk-{chunk}'
        t0 = time.monotonic()
        v = np.asarray(a[lo:hi, iy-12:iy+13, ix-12:ix+13], dtype="<f4")
        elapsed = time.monotonic() - t0
        assert v.shape == (hi-lo, 25, 25)
        assert not np.isinf(v).any()
        finite = np.isfinite(v)
        if finite.any():
            assert np.min(v[finite]) >= lower and np.max(v[finite]) <= upper
        # Raw little-endian C-order cube; retain NaNs, no interpolation.
        raw = v.tobytes(order="C")
        (OUT / (key + ".f32")).write_bytes(raw)
        rows.append({"key": key, "variable": variable, "station": s["station"], "first_epoch": first, "last_epoch_exclusive": last,
                     "time_index_start": lo, "time_index_end_exclusive": hi,
                     "iy": iy, "ix": ix, "shape": f"{hi-lo}x25x25",
                     "decoded_bytes": len(raw), "finite": int(finite.sum()),
                     "center_finite": int(finite[:,12,12].sum()),
                     "inner9_finite": int(finite[:,8:17,8:17].sum()),
                     "complete_patch_hours": int(finite.all(axis=(1,2)).sum()),
                     "sha256": hashlib.sha256(raw).hexdigest(),
                     "wall_seconds": round(elapsed,6)})
        # Persist partial accounting even if a later read fails.
        with (OUT / "summary.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(rows[-1], flush=True)
        del v, finite, raw
assert len(rows) == 12
