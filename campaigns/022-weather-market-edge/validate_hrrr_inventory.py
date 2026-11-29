#!/usr/bin/env python3
"""Validate point-in-time metadata for the frozen C022 HRRR +7 archive rows."""
import csv
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def parse(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_dates = [datetime(2026, 11, d, tzinfo=timezone.utc).date().isoformat()
                      for d in range(16, 28)]
    if [r["target_date"] for r in rows] != expected_dates:
        raise ValueError("HRRR inventory must contain the frozen Nov 16-27 dates in order")
    for row in rows:
        target_date = row["target_date"]
        target = parse(row["target_utc"])
        cycle = parse(row["model_cycle"])
        cutoff = parse(row["cutoff_utc"])
        published = parse(row["last_modified_utc"])
        if row["http_status"] != "200" or int(row["content_length_bytes"]) <= 0:
            raise ValueError(f"missing HRRR object for {target_date}")
        if target != datetime.fromisoformat(target_date).replace(hour=19, tzinfo=timezone.utc):
            raise ValueError(f"unexpected target time for {target_date}")
        if cycle != target.replace(hour=12) or row["forecast_hour"] != "7":
            raise ValueError(f"HRRR cycle/lead does not target {target_date} 19Z")
        if row["field"] != "TMP:2 m above ground" or cutoff != target - timedelta(minutes=30):
            raise ValueError(f"field or issue cutoff differs for {target_date}")
        if published > cutoff:
            raise ValueError(f"HRRR object was published after issue cutoff for {target_date}")
        expected_minutes = (cutoff - published).total_seconds() / 60
        if abs(float(row["available_minutes_before_cutoff"]) - expected_minutes) > 0.011:
            raise ValueError(f"publication margin does not match timestamps for {target_date}")
        expected_url = ("https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
                        f"hrrr.{target_date.replace('-', '')}/conus/hrrr.t12z.wrfsfcf07.grib2")
        if row["source_url"] != expected_url:
            raise ValueError(f"unexpected archive object URL for {target_date}")
    print(f"validated {len(rows)} HRRR objects; all precede cutoff by at least "
          f"{min(float(r['available_minutes_before_cutoff']) for r in rows):.2f} minutes")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except (IndexError, KeyError, ValueError) as error:
        print(f"HRRR inventory validation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
