#!/usr/bin/env python3
"""Check candidate NDFD indices against official ForecastEx RTMA values."""
import argparse
import csv
import datetime as dt
import math
from pathlib import Path

import eccodes


def round_away(value):
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grib", required=True)
    parser.add_argument("--points", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--date", required=True, help="YYYYMMDD")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    day = dt.datetime.strptime(args.date, "%Y%m%d").date()
    target = int(dt.datetime.combine(day, dt.time(19), dt.timezone.utc).timestamp())
    with Path(args.points).open(newline="") as stream:
        points = {r["city"]: r for r in csv.DictReader(stream)}
    actuals = {}
    with Path(args.observations).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["local_date"] == args.date and int(row["valid_utc_s"]) == target:
                actuals[row["city"]] = int(row["F_rounded"])
    with Path(args.grib).open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError("input does not contain a GRIB2 message")
        try:
            expected = {"shortName": "2t", "typeOfLevel": "heightAboveGround",
                        "level": 2, "dataDate": int(args.date), "dataTime": 1900,
                        "forecastTime": 0, "validityDate": int(args.date),
                        "validityTime": 1900, "gridType": "lambert",
                        "numberOfPoints": 2345 * 1597}
            actual = {key: eccodes.codes_get(gid, key) for key in expected}
            if actual != expected:
                raise ValueError(f"unexpected RTMA message identity/grid: {actual}")
            values = eccodes.codes_get_array(gid, "values")
            rows = []
            for city, point in points.items():
                i, j = int(point["ndfd_i"]), int(point["ndfd_j"])
                k = j * 2345 + i
                kelvin = float(values[k])
                fahrenheit = (kelvin - 273.15) * 9 / 5 + 32
                resolution = round_away(fahrenheit)
                official = actuals.get(city)
                rows.append({"city": city, "point_status": point["point_status"],
                             "i": i, "j": j, "k": k,
                             "analysis_kelvin": f"{kelvin:.8f}",
                             "analysis_f": f"{fahrenheit:.8f}",
                             "rounded_resolution_f": resolution,
                             "official_resolution_f": "" if official is None else official,
                             "parity": "missing" if official is None else
                                      ("match" if resolution == official else "mismatch")})
        finally:
            eccodes.codes_release(gid)
    with Path(args.output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    mismatches = [r for r in rows if r["parity"] != "match"]
    print(f"RTMA point checks date={args.date} matches={len(rows)-len(mismatches)}/{len(rows)}")
    if mismatches:
        for row in mismatches:
            print(f"{row['city']}: candidate={row['rounded_resolution_f']} official={row['official_resolution_f']} ({row['parity']})")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
