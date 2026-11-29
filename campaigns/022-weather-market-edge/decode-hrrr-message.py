#!/usr/bin/env python3
"""Decode the indexed HRRR TMP-at-2m message for a frozen C022 target."""
import argparse
import csv
import hashlib
from pathlib import Path

import eccodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grib", required=True)
    parser.add_argument("--points", required=True)
    parser.add_argument("--date", required=True, help="YYYYMMDD target date")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = Path(args.grib).read_bytes()
    source_sha = hashlib.sha256(data).hexdigest()
    with Path(args.points).open(newline="") as stream:
        points = list(csv.DictReader(stream))

    with Path(args.grib).open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError("input does not contain a GRIB2 message")
        try:
            expected = {"shortName": "2t", "typeOfLevel": "heightAboveGround",
                        "level": 2, "dataDate": int(args.date), "dataTime": 1200,
                        "forecastTime": 7, "validityDate": int(args.date),
                        "validityTime": 1900}
            actual = {key: eccodes.codes_get(gid, key) for key in expected}
            if actual != expected:
                raise ValueError(f"unexpected HRRR message identity: {actual}")
            nearest_rows = []
            for point in points:
                near = eccodes.codes_grib_find_nearest(
                    gid, float(point["latitude"]), float(point["longitude"]))[0]
                k = int(point["ndfd_j"]) * 2345 + int(point["ndfd_i"])
                nearest_rows.append({
                    "city": point["city"], "point_status": point["point_status"],
                    "source_latitude": point["latitude"], "source_longitude": point["longitude"],
                    "ndfd_i": point["ndfd_i"], "ndfd_j": point["ndfd_j"],
                    "ndfd_k": k, "hrrr_nearest_index": near["index"],
                    "hrrr_latitude": f"{near['lat']:.8f}",
                    "hrrr_longitude_east": f"{near['lon']:.8f}",
                    "distance_km": f"{near['distance']:.6f}",
                    "forecast_kelvin": f"{near['value']:.8f}",
                    "forecast_f": f"{(near['value'] - 273.15) * 9 / 5 + 32:.8f}",
                    "model_cycle_utc": f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}T12:00:00Z",
                    "valid_utc": f"{args.date[:4]}-{args.date[4:6]}-{args.date[6:]}T19:00:00Z",
                    "message_sha256": source_sha,
                })
        finally:
            eccodes.codes_release(gid)

    with Path(args.output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(nearest_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(nearest_rows)
    print(f"decoded {len(nearest_rows)} city points for {args.date}; message_sha256={source_sha}")


if __name__ == "__main__":
    main()
