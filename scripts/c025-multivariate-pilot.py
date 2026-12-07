"""Acquisition only. Read fixed regional temperature windows from a pinned snapshot."""
import csv
import datetime as dt
import hashlib
import json
import pathlib
import time
import icechunk
import numpy as np
import zarr

ROOT = pathlib.Path("results/C025")
OUT = ROOT / "s01/multivariate-pilot"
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
    for month in (1, 7):
        start = dt.datetime(2024, month, 15, tzinfo=dt.timezone.utc)
        # Seven days of issue origins, with 48 hours of causal history.
        first = int(start.timestamp()) - 48 * 3600
        last = int(start.timestamp()) + 168 * 3600
        lo = (first - axes["time_first"]) // 3600
        hi = (last - axes["time_first"]) // 3600
        assert hi - lo == 216 and 0 <= lo < hi <= a.shape[0]
        assert (hi - 1) // 2160 == lo // 2160
        for s in sites:
            iy, ix = int(s["iy"]), int(s["ix"])
            key = f'{variable}-{s["station"]}-2024-{month:02d}'
            t0 = time.monotonic()
            v = np.asarray(a[lo:hi, iy-12:iy+13, ix-12:ix+13], dtype="<f4")
            elapsed = time.monotonic() - t0
            assert v.shape == (216, 25, 25)
            assert not np.isinf(v).any()
            finite = np.isfinite(v)
            if finite.any():
                assert np.min(v[finite]) >= lower and np.max(v[finite]) <= upper
            # Raw little-endian C-order cube; retain NaNs, no interpolation.
            raw = v.tobytes(order="C")
            (OUT / (key + ".f32")).write_bytes(raw)
            rows.append({"key": key, "variable": variable, "station": s["station"], "first_epoch": first, "last_epoch_exclusive": last,
                         "time_index_start": lo, "time_index_end_exclusive": hi,
                         "iy": iy, "ix": ix, "shape": "216x25x25",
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
assert len(rows) == 20
