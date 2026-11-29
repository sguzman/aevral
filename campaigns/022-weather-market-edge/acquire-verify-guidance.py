#!/usr/bin/env python3
"""Acquire frozen HRRR/RTMA fields and verify candidate ForecastEx grid points."""
import argparse
import csv
import datetime as dt
import hashlib
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import eccodes


DATES = [f"202611{day:02d}" for day in range(16, 28)]
RTMA_BASE = "https://noaa-rtma-pds.s3.amazonaws.com"
HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, timeout=180):
    request = urllib.request.Request(url, headers={"User-Agent": "aevral-C022/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f"HTTP {response.status} from {url}")
        return response.read(), response.headers


def get_index(url, path):
    path = Path(path)
    if path.exists():
        return path.read_bytes()
    body, _ = fetch(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def head_metadata(url):
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "aevral-C022/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise ValueError(f"HTTP {response.status} for HEAD {url}")
        modified = response.headers.get("Last-Modified")
        length = response.headers.get("Content-Length")
        if not modified or not length:
            raise ValueError(f"missing Last-Modified or Content-Length for {url}")
        return dt.datetime.strptime(modified, "%a, %d %b %Y %H:%M:%S %Z").replace(
            tzinfo=dt.timezone.utc), int(length)


def index_range(lines, level, product):
    parsed = []
    for line in lines.decode("ascii").splitlines():
        fields = line.split(":")
        if len(fields) < 7:
            continue
        if fields[3] == "TMP" and fields[4] == level and fields[5] == product:
            parsed.append((int(fields[0]), int(fields[1]), line))
    if len(parsed) != 1:
        raise ValueError(f"expected one TMP {level} {product} index row; found {len(parsed)}")
    record, start, text = parsed[0]
    following = [line.split(":") for line in lines.decode("ascii").splitlines()
                 if line.split(":")[0].isdigit()
                 and int(line.split(":")[0]) == record + 1]
    if len(following) != 1:
        raise ValueError(f"cannot find index record after {record}")
    end = int(following[0][1]) - 1
    if end < start:
        raise ValueError("invalid GRIB byte range")
    return start, end, text


def download_range(url, start, end, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = path.stat().st_size if path.exists() else 0
    total = end - start + 1
    if size > total:
        raise ValueError(f"cached range is oversized: {path}")
    chunk_size = 1024 * 1024
    while size < total:
        first = start + size
        last = min(end, first + chunk_size - 1)
        expected = last - first + 1
        for attempt in range(1, 6):
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={first}-{last}",
                                 "User-Agent": "aevral-C022/1.0"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status != 206:
                        raise ValueError(
                            f"expected HTTP 206 for byte range, got {response.status}: {url}")
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {first}-{last}/"):
                        raise ValueError(f"unexpected Content-Range {content_range!r}")
                    body = response.read(expected + 1)
                    if len(body) != expected:
                        raise ValueError(
                            f"range body size mismatch for {first}-{last}: {len(body)}")
                with path.open("ab") as output:
                    output.write(body)
                size += len(body)
                print(f"downloaded {path.name} {size}/{total} bytes", flush=True)
                break
            except (TimeoutError, urllib.error.URLError, ConnectionError) as error:
                if attempt == 5:
                    raise
                print(f"retrying {path.name} range {first}-{last} after {error!r}",
                      file=sys.stderr, flush=True)
                time.sleep(min(2 ** attempt, 30))
        else:
            raise ValueError(f"range fetch attempts exhausted for {path} {first}-{last}")
        size = path.stat().st_size
    if size != total:
        raise ValueError(f"range byte count mismatch: {path} has {size}")
    return sha256(path)


def round_away(value):
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def decode_identity(path, expected):
    with Path(path).open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError(f"not a GRIB2 message: {path}")
        try:
            actual = {key: eccodes.codes_get(gid, key) for key in expected}
            if actual != expected:
                raise ValueError(f"GRIB identity mismatch for {path}: {actual}")
            return gid
        except Exception:
            eccodes.codes_release(gid)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--points", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--verify-remote", action="store_true",
                        help="HEAD-check HRRR Last-Modified and size against the frozen inventory")
    parser.add_argument("--dates", nargs="*", default=DATES,
                        help="subset for a decoder smoke test; locked evaluation uses all dates")
    args = parser.parse_args()
    cache = Path(args.cache_dir)
    out = Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    inventory = {r["target_date"].replace("-", ""): r
                 for r in csv.DictReader(Path(args.inventory).open(newline=""))}
    points = list(csv.DictReader(Path(args.points).open(newline="")))
    observations = {}
    for row in csv.DictReader(Path(args.observations).open(newline="")):
        target_day = dt.datetime.strptime(row["local_date"], "%Y%m%d").date()
        target_epoch = int(dt.datetime.combine(
            target_day, dt.time(19), dt.timezone.utc).timestamp())
        if int(row["valid_utc_s"]) == target_epoch:
            observations[(row["city"], row["local_date"])] = int(row["F_rounded"])

    parity_rows, forecast_rows, source_rows = [], [], []
    for day in args.dates:
        if day not in DATES or day not in inventory:
            raise ValueError(f"date is not in the frozen C022 inventory: {day}")
        cutoff = dt.datetime.strptime(day, "%Y%m%d").replace(
            hour=18, minute=30, tzinfo=dt.timezone.utc)
        record = inventory[day]
        published = dt.datetime.fromisoformat(record["last_modified_utc"].replace("Z", "+00:00"))
        if record["http_status"] != "200" or published > cutoff:
            raise ValueError(f"HRRR forecast unavailable by cutoff for {day}")

        hrrr_root = f"{HRRR_BASE}/hrrr.{day}/conus/hrrr.t12z.wrfsfcf07.grib2"
        rtma_root = f"{RTMA_BASE}/rtma2p5.{day}/rtma2p5.t19z.2dvaranl_ndfd.grb2_wexp"
        if args.verify_remote:
            remote_modified, remote_size = head_metadata(hrrr_root)
            locked_modified = dt.datetime.fromisoformat(
                record["last_modified_utc"].replace("Z", "+00:00"))
            if remote_modified != locked_modified or remote_size != int(record["content_length_bytes"]):
                raise ValueError(f"HRRR archive metadata changed for {day}: "
                                 f"{remote_modified.isoformat()} {remote_size}")
        hrrr_idx = get_index(hrrr_root + ".idx", cache / f"hrrr-{day}.idx")
        rtma_idx = get_index(rtma_root + ".idx", cache / f"rtma-{day}.idx")
        hrrr_start, hrrr_end, hrrr_label = index_range(
            hrrr_idx, "2 m above ground", "7 hour fcst")
        rtma_start, rtma_end, rtma_label = index_range(
            rtma_idx, "2 m above ground", "anl")
        hrrr_msg = cache / f"hrrr-{day}-t12-f07.grib2"
        rtma_msg = cache / f"rtma-{day}-t19.grib2"
        hrrr_hash = download_range(hrrr_root, hrrr_start, hrrr_end, hrrr_msg)
        rtma_hash = download_range(rtma_root, rtma_start, rtma_end, rtma_msg)

        hrrr_expected = {"shortName": "2t", "typeOfLevel": "heightAboveGround",
                         "level": 2, "dataDate": int(day), "dataTime": 1200,
                         "forecastTime": 7, "validityDate": int(day),
                         "validityTime": 1900}
        rtma_expected = {"shortName": "2t", "typeOfLevel": "heightAboveGround",
                         "level": 2, "dataDate": int(day), "dataTime": 1900,
                         "forecastTime": 0, "validityDate": int(day),
                         "validityTime": 1900, "gridType": "lambert",
                         "numberOfPoints": 2345 * 1597}
        hrrr_gid = decode_identity(hrrr_msg, hrrr_expected)
        rtma_gid = decode_identity(rtma_msg, rtma_expected)
        try:
            rtma_values = eccodes.codes_get_array(rtma_gid, "values")
            valid_for_day = dt.datetime.strptime(day, "%Y%m%d").date()
            target = int(dt.datetime.combine(valid_for_day, dt.time(19), dt.timezone.utc).timestamp())
            for point in points:
                city = point["city"]
                i, j = int(point["ndfd_i"]), int(point["ndfd_j"])
                k = j * 2345 + i
                kelvin = float(rtma_values[k])
                temp_f = (kelvin - 273.15) * 9 / 5 + 32
                resolution = round_away(temp_f)
                official = observations.get((city, day))
                parity = "missing" if official is None else ("match" if resolution == official else "mismatch")
                parity_rows.append({"city": city, "local_date": day, "point_status": point["point_status"],
                                    "i": i, "j": j, "k": k, "analysis_kelvin": f"{kelvin:.8f}",
                                    "analysis_f": f"{temp_f:.8f}", "rounded_resolution_f": resolution,
                                    "official_resolution_f": "" if official is None else official,
                                    "parity": parity})
                if parity != "match":
                    raise ValueError(f"RTMA candidate parity failed: {city} {day} {resolution} vs {official}")
                nearest = eccodes.codes_grib_find_nearest(
                    hrrr_gid, float(point["latitude"]), float(point["longitude"]))[0]
                forecast_rows.append({"city": city, "local_date": day,
                                      "point_status": point["point_status"], "forecast_k": k,
                                      "forecast_kelvin": f"{nearest['value']:.8f}",
                                      "forecast_f": f"{(nearest['value']-273.15)*9/5+32:.8f}",
                                      "hrrr_latitude": f"{nearest['lat']:.8f}",
                                      "hrrr_longitude_east": f"{nearest['lon']:.8f}",
                                      "hrrr_distance_km": f"{nearest['distance']:.6f}",
                                      "actual_f": official,
                                      "model_cycle_utc": f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00:00Z",
                                      "valid_utc": f"{day[:4]}-{day[4:6]}-{day[6:]}T19:00:00Z"})
        finally:
            eccodes.codes_release(hrrr_gid)
            eccodes.codes_release(rtma_gid)
        for label, index_bytes, idx_url, start, end, field_url, message_hash in (
            ("HRRR", hrrr_idx, hrrr_root + ".idx", hrrr_start, hrrr_end, hrrr_root, hrrr_hash),
            ("RTMA", rtma_idx, rtma_root + ".idx", rtma_start, rtma_end, rtma_root, rtma_hash)):
            source_rows.append({"date": day, "product": label, "index_url": idx_url,
                                "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
                                "index_record": hrrr_label if label == "HRRR" else rtma_label,
                                "field_url": field_url, "range_start": start, "range_end": end,
                                "message_bytes": end-start+1, "message_sha256": message_hash,
                                "eccodes_api_version": eccodes.codes_get_api_version()})

    for name, rows in (("rtma-grid-parity.csv", parity_rows),
                       ("hrrr-point-forecasts.csv", forecast_rows),
                       ("forecast-source-manifest.csv", source_rows)):
        path = out / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"RTMA grid parity {len(parity_rows)}/{len(parity_rows)} rows matched official resolution values")
    print(f"decoded HRRR {len(forecast_rows)} forecasts for {len(args.dates)} dates")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, urllib.error.URLError) as error:
        print(f"C022 HRRR/RTMA verification failed: {error}", file=sys.stderr)
        raise SystemExit(1)
