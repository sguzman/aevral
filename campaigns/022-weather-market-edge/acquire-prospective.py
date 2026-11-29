#!/usr/bin/env python3
"""Acquire a same-day, point-in-time C022 13:00 CT forecast package.

Production mode is intentionally manual and fail-closed: the run must begin
on the target date after the 12Z HRRR cycle is published and at least five
minutes before the 12:30 CT market cutoff. Historical mode exists only for
CI dry-runs and must never be committed as a prospective forecast.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import math
import re
import time
import urllib.error
import urllib.request
from decimal import Decimal, ROUND_HALF_UP
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import eccodes


UTC = dt.timezone.utc
HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
PAIRS_BASE = "https://forecastex-public-data.s3.amazonaws.com/pairs"
HOURLY_BASE = "https://data.forecastex.com/supplemental_data/weather"
CITIES = {
    "las_vegas": {"ticker": "LAS", "zone": "America/Los_Angeles"},
    "miami": {"ticker": "MIA", "zone": "America/New_York"},
    "los_angeles": {"ticker": "LAX", "zone": "America/Los_Angeles"},
    "new_york_city": {"ticker": "LGA", "zone": "America/New_York"},
    "san_francisco": {"ticker": "SFO", "zone": "America/Los_Angeles"},
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def request_bytes(url, method="GET", headers=None, timeout=90, max_bytes=25_000_000):
    request_headers = {"User-Agent": "aevral-C022/1.0"}
    request_headers.update(headers or {})
    request = urllib.request.Request(url, method=method, headers=request_headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status not in (200, 206):
            raise ValueError(f"HTTP {response.status} from {url}")
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError(f"response exceeds {max_bytes} bytes: {url}")
        return body, response.headers, response.status


def head_metadata(url):
    _, headers, status = request_bytes(url, method="HEAD", timeout=60, max_bytes=1)
    if status != 200:
        raise ValueError(f"HRRR HEAD returned HTTP {status}")
    modified = headers.get("Last-Modified")
    length = headers.get("Content-Length")
    if not modified or not length:
        raise ValueError("HRRR object lacks Last-Modified or Content-Length")
    published = parsedate_to_datetime(modified).astimezone(UTC)
    return published, int(length)


def index_range(index_bytes):
    lines = index_bytes.decode("ascii").splitlines()
    matches = []
    for line in lines:
        fields = line.split(":")
        if len(fields) >= 6 and fields[3] == "TMP" and fields[4] == "2 m above ground" and fields[5] == "7 hour fcst":
            matches.append((int(fields[0]), int(fields[1]), line))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one HRRR 2m TMP 7-hour field; found {len(matches)}")
    record, start, label = matches[0]
    following = []
    for line in lines:
        fields = line.split(":")
        if fields and fields[0].isdigit() and int(fields[0]) == record + 1:
            following.append(fields)
    if len(following) != 1:
        raise ValueError(f"cannot determine byte-range end after HRRR index record {record}")
    end = int(following[0][1]) - 1
    if end < start:
        raise ValueError("invalid HRRR byte range")
    return start, end, label


def download_range(url, start, end, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = end - start + 1
    if path.exists():
        size = path.stat().st_size
        if size != total:
            raise ValueError(f"cached HRRR range has wrong size: {size} != {total}")
        return sha256_file(path)
    chunk_size = 1024 * 1024
    with path.open("wb") as output:
        cursor = start
        while cursor <= end:
            last = min(end, cursor + chunk_size - 1)
            expected = last - cursor + 1
            for attempt in range(1, 6):
                try:
                    body, headers, status = request_bytes(
                        url, headers={"Range": f"bytes={cursor}-{last}"},
                        timeout=90, max_bytes=expected)
                    content_range = headers.get("Content-Range", "")
                    if status != 206 or not content_range.startswith(f"bytes {cursor}-{last}/"):
                        raise ValueError(f"invalid range response: {status} {content_range}")
                    if len(body) != expected:
                        raise ValueError(f"range length mismatch: {len(body)} != {expected}")
                    output.write(body)
                    break
                except (TimeoutError, urllib.error.URLError, ConnectionError):
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 20))
            cursor = last + 1
    if path.stat().st_size != total:
        raise ValueError("downloaded HRRR field byte count mismatch")
    return sha256_file(path)


def iso_epoch_ns(value):
    match = re.fullmatch(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})",
        value,
    )
    if not match:
        raise ValueError(f"invalid ISO timestamp: {value!r}")
    base = dt.datetime.fromisoformat(match.group(1) + match.group(3)).astimezone(UTC)
    epoch = dt.datetime(1970, 1, 1, tzinfo=UTC)
    seconds = int((base - epoch).total_seconds())
    fraction = int(((match.group(2) or "") + "000000000")[:9])
    return seconds * 1_000_000_000 + fraction


def parse_clock(value, expected_zone):
    match = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))? (AM|PM) (PST|EST)", value.strip())
    if not match or match.group(5) != expected_zone:
        raise ValueError(f"unexpected ForecastEx local clock: {value!r}")
    hour, minute, second = int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    if not 1 <= hour <= 12 or minute > 59 or second > 59:
        raise ValueError(f"invalid ForecastEx local clock: {value!r}")
    hour = hour % 12 + (12 if match.group(4) == "PM" else 0)
    return dt.time(hour, minute, second)


def parse_hourly_csv(body, city, day, target, data_cutoff):
    text = body.decode("utf-8-sig")
    lines = text.splitlines()
    expected_header = "Local Time,Resolution Value (F),Raw Value (Kelvin),Publication time"
    if len(lines) < 4 or lines[3].strip() != expected_header:
        raise ValueError(f"{city}: unexpected hourly settlement CSV header")
    zone = ZoneInfo(CITIES[city]["zone"])
    zone_abbr = "EST" if CITIES[city]["zone"] == "America/New_York" else "PST"
    local_day = dt.datetime.strptime(day, "%Y%m%d").date()
    rows = []
    seen = set()
    for row in csv.DictReader(lines[3:]):
        if (not row.get("Local Time") or not row.get("Resolution Value (F)")
                or not row.get("Raw Value (Kelvin)") or not row.get("Publication time")):
            continue
        valid_clock = parse_clock(row["Local Time"], zone_abbr)
        published_clock = parse_clock(row["Publication time"], zone_abbr)
        valid_local = dt.datetime.combine(local_day, valid_clock, zone)
        published_local = dt.datetime.combine(local_day, published_clock, zone)
        if published_local < valid_local:
            published_local += dt.timedelta(days=1)
        valid_utc = int(valid_local.astimezone(UTC).timestamp())
        published_utc = int(published_local.astimezone(UTC).timestamp())
        kelvin = Decimal(row["Raw Value (Kelvin)"])
        fahrenheit = (kelvin - Decimal("273.15")) * Decimal(9) / Decimal(5) + Decimal(32)
        rounded = int(fahrenheit.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        official = int(row["Resolution Value (F)"])
        if rounded != official:
            raise ValueError(f"{city} {row['Local Time']}: ForecastEx Fahrenheit rounding mismatch")
        if published_utc - valid_utc > 5400:
            continue
        if valid_utc >= target or published_utc > data_cutoff:
            continue
        if valid_utc in seen:
            raise ValueError(f"{city}: duplicate valid-hour observation")
        seen.add(valid_utc)
        rows.append({
            "city": city, "local_date": day, "valid_utc_s": valid_utc,
            "published_utc_s": published_utc,
            "kelvin_cent": int((kelvin * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
            "F_rounded": rounded,
        })
    rows.sort(key=lambda r: r["valid_utc_s"])
    if len(rows) < 6:
        raise ValueError(f"{city}: fewer than six observations published by the cutoff")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-date", required=True, help="YYYYMMDD; fixed 13:00 CT target")
    parser.add_argument("--points", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--historical-test", action="store_true",
                        help="historical CI only; never a prospective issue")
    parser.add_argument("--skip-market", action="store_true",
                        help="production issue mode: defer final transaction marks until after cutoff")
    args = parser.parse_args()

    day = args.target_date
    local_day = dt.datetime.strptime(day, "%Y%m%d").date()
    target_dt = dt.datetime.combine(local_day, dt.time(19), UTC)
    cutoff_dt = target_dt - dt.timedelta(minutes=30)
    target = int(target_dt.timestamp())
    cutoff = int(cutoff_dt.timestamp())
    issued_dt = dt.datetime.now(UTC)
    if not args.historical_test:
        chicago_day = issued_dt.astimezone(ZoneInfo("America/Chicago")).date()
        if chicago_day != local_day:
            raise ValueError("production issue must run on the target date in America/Chicago")
        if issued_dt.timestamp() < target - 6 * 3600:
            raise ValueError("same-day 12Z HRRR cycle is not yet eligible")
        if issued_dt.timestamp() > cutoff - 300:
            raise ValueError("too close to or past the 12:30 CT cutoff; no backdated forecast allowed")
        mode = "prospective_issue"
        issued = issued_dt.isoformat().replace("+00:00", "Z")
    else:
        mode = "historical_dry_run_not_a_prospective_forecast"
        issued = "NOT_ISSUED"

    points = list(csv.DictReader(Path(args.points).open(newline="")))
    if {r["city"] for r in points} != set(CITIES):
        raise ValueError("candidate point file must contain exactly the five locked cities")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite existing prospective package: {out}")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    observation_rows, manifest_rows = [], []
    for city in CITIES:
        url = f"{HOURLY_BASE}/{city}/fex_hourly_temperatures_{city}_{day}.csv"
        body, headers, status = request_bytes(url, timeout=30, max_bytes=100_000)
        if status != 200:
            raise ValueError(f"{city}: hourly settlement CSV returned HTTP {status}")
        raw_path = raw / f"settlement-{city}-{day}.csv"
        raw_path.write_bytes(body)
        parsed = parse_hourly_csv(body, city, day, target, int(issued_dt.timestamp()) if mode == "prospective_issue" else cutoff)
        observation_rows.extend(parsed)
        manifest_rows.append({
            "source": "forecast-ex-hourly-observations", "city": city, "url": url,
            "http_status": status, "bytes": len(body), "sha256": sha256_bytes(body),
            "last_modified_utc": headers.get("Last-Modified", ""),
            "content_length_bytes": headers.get("Content-Length", ""),
            "published_before_cutoff": True,
        })

    hrrr_url = f"{HRRR_BASE}/hrrr.{day}/conus/hrrr.t12z.wrfsfcf07.grib2"
    hrrr_published, hrrr_size = head_metadata(hrrr_url)
    data_cutoff = int(issued_dt.timestamp()) if mode == "prospective_issue" else cutoff
    if hrrr_published.timestamp() > data_cutoff:
        raise ValueError("HRRR 12Z+7 field was not published by the locked cutoff")
    index_url = hrrr_url + ".idx"
    index_body, _, _ = request_bytes(index_url, timeout=60, max_bytes=5_000_000)
    start, end, index_label = index_range(index_body)
    message_path = raw / f"hrrr-{day}-t12-f07.grib2"
    message_hash = download_range(hrrr_url, start, end, message_path)
    with message_path.open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError("HRRR range does not contain a GRIB2 message")
        try:
            expected = {
                "shortName": "2t", "typeOfLevel": "heightAboveGround",
                "level": 2, "dataDate": int(day), "dataTime": 1200,
                "forecastTime": 7, "validityDate": int(day), "validityTime": 1900,
            }
            actual = {key: eccodes.codes_get(gid, key) for key in expected}
            if actual != expected:
                raise ValueError(f"HRRR message identity mismatch: {actual}")
            hrrr_rows = []
            for point in points:
                nearest = eccodes.codes_grib_find_nearest(
                    gid, float(point["latitude"]), float(point["longitude"]))[0]
                kelvin = Decimal(str(nearest["value"]))
                fahrenheit = (kelvin - Decimal("273.15")) * Decimal(9) / Decimal(5) + Decimal(32)
                hrrr_rows.append({
                    "city": point["city"], "local_date": day,
                    "point_status": point["point_status"],
                    "forecast_k": int(point["ndfd_j"]) * 2345 + int(point["ndfd_i"]),
                    "forecast_kelvin": f"{float(kelvin):.8f}",
                    "forecast_f": f"{float(fahrenheit):.8f}",
                    "hrrr_latitude": f"{nearest['lat']:.8f}",
                    "hrrr_longitude_east": f"{nearest['lon']:.8f}",
                    "hrrr_distance_km": f"{nearest['distance']:.6f}",
                    "actual_f": "",
                    "model_cycle_utc": f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00:00Z",
                    "valid_utc": f"{day[:4]}-{day[4:6]}-{day[6:]}T19:00:00Z",
                })
        finally:
            eccodes.codes_release(gid)
    manifest_rows.extend([
        {
            "source": "noaa-hrrr-index", "city": "all", "url": index_url,
            "http_status": 200, "bytes": len(index_body), "sha256": sha256_bytes(index_body),
            "last_modified_utc": "", "content_length_bytes": "",
            "published_before_cutoff": True,
        },
        {
            "source": "noaa-hrrr-2m-tmp-12z-f07", "city": "all", "url": hrrr_url,
            "http_status": 200, "bytes": message_path.stat().st_size, "sha256": message_hash,
            "last_modified_utc": hrrr_published.isoformat().replace("+00:00", "Z"),
            "content_length_bytes": hrrr_size,
            "published_before_cutoff": True,
        },
    ])

    marks = []
    coverage = []
    market_capture_mode = "deferred_until_after_cutoff" if args.skip_market else "historical_dry_run_only"
    if args.skip_market:
        for city in CITIES:
            coverage.append({
                "city": city, "target_date": day,
                "contracts_with_fresh_marks": 0, "latest_mark_time": "",
                "status": "deferred_until_after_cutoff_capture",
            })
    else:
        pairs_url = f"{PAIRS_BASE}/pairs_{day}.csv"
        pairs_body, _, pairs_status = request_bytes(pairs_url, timeout=90, max_bytes=25_000_000)
        if pairs_status != 200:
            raise ValueError(f"ForecastEx pairs archive returned HTTP {pairs_status}")
        pairs_text = pairs_body.decode("utf-8-sig")
        pair_reader = csv.DictReader(io.StringIO(pairs_text))
        expected_header = ["pair_id", "event_contract", "expiration_date", "quantity",
                           "yes_price", "no_price", "pair_time"]
        if pair_reader.fieldnames != expected_header:
            raise ValueError(f"unexpected ForecastEx pairs schema: {pair_reader.fieldnames}")
        date_code = f"{day[4:6]}{day[6:8]}{day[2:4]}13"
        ticker_to_city = {v["ticker"]: k for k, v in CITIES.items()}
        best = {}
        pattern = re.compile(rf"^HRU(LAS|MIA|LAX|LGA|SFO)_{date_code}_(-?\d+)$")
        for row in pair_reader:
            match = pattern.fullmatch(row["event_contract"])
            if not match:
                continue
            city = ticker_to_city[match.group(1)]
            expiry = dt.datetime.fromisoformat(row["expiration_date"]).astimezone(UTC)
            if int(expiry.timestamp()) != target:
                raise ValueError(f"wrong expiry for {row['event_contract']}")
            pair_time_ns = iso_epoch_ns(row["pair_time"])
            age_ns = cutoff * 1_000_000_000 - pair_time_ns
            if age_ns < 0 or age_ns > 1800 * 1_000_000_000:
                continue
            yes, no = Decimal(row["yes_price"]), Decimal(row["no_price"])
            if yes + no != Decimal("1.00") or not (0 < yes < 1 and 0 < no < 1):
                raise ValueError(f"invalid paired prices for {row['event_contract']}")
            if int(row["quantity"]) < 1:
                raise ValueError(f"invalid pair quantity for {row['event_contract']}")
            key = row["event_contract"]
            candidate = (pair_time_ns, row["pair_id"], row, city, match.group(2))
            if key not in best or candidate[:2] > best[key][:2]:
                best[key] = candidate
        for _, _, row, city, strike in sorted(best.values(), key=lambda x: (x[3], int(x[4]))):
            marks.append({
                "contract": row["event_contract"], "city": city,
                "target_utc_s": target, "strike_f": int(strike),
                "lead_minutes": 30, "mark_time": row["pair_time"],
                "yes_mark": row["yes_price"], "no_mark": row["no_price"],
                "pair_id": row["pair_id"],
            })
        for city in CITIES:
            city_marks = [r for r in marks if r["city"] == city]
            coverage.append({
                "city": city, "target_date": day,
                "contracts_with_fresh_marks": len(city_marks),
                "latest_mark_time": max((r["mark_time"] for r in city_marks), default=""),
                "status": "marks_available" if city_marks else "no_fresh_transaction_mark",
            })
        manifest_rows.append({
            "source": "forecastex-paired-transaction-archive", "city": "all",
            "url": pairs_url, "http_status": pairs_status, "bytes": len(pairs_body),
            "sha256": sha256_bytes(pairs_body), "last_modified_utc": "",
            "content_length_bytes": "", "published_before_cutoff": True,
        })

    manifest_rows.extend([
        {
            "source": "acquisition-script", "city": "all",
            "url": "campaigns/022-weather-market-edge/acquire-prospective.py",
            "http_status": "", "bytes": Path(__file__).stat().st_size,
            "sha256": sha256_file(__file__), "last_modified_utc": "",
            "content_length_bytes": "", "published_before_cutoff": "",
        },
        {
            "source": "candidate-grid-points", "city": "all", "url": args.points,
            "http_status": "", "bytes": Path(args.points).stat().st_size,
            "sha256": sha256_file(args.points), "last_modified_utc": "",
            "content_length_bytes": "", "published_before_cutoff": "",
        },
    ])

    def write(name, rows, fields):
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    observation_fields = ["city", "local_date", "valid_utc_s", "published_utc_s", "kelvin_cent", "F_rounded"]
    hrrr_fields = ["city", "local_date", "point_status", "forecast_k", "forecast_kelvin",
                   "forecast_f", "hrrr_latitude", "hrrr_longitude_east", "hrrr_distance_km",
                   "actual_f", "model_cycle_utc", "valid_utc"]
    mark_fields = ["contract", "city", "target_utc_s", "strike_f", "lead_minutes",
                   "mark_time", "yes_mark", "no_mark", "pair_id"]
    coverage_fields = ["city", "target_date", "contracts_with_fresh_marks", "latest_mark_time", "status"]
    manifest_fields = ["source", "city", "url", "http_status", "bytes", "sha256",
                       "last_modified_utc", "content_length_bytes", "published_before_cutoff"]
    write("target-observations.csv", observation_rows, observation_fields)
    write("target-hrrr.csv", hrrr_rows, hrrr_fields)
    write("marks.csv", marks, mark_fields)
    write("market-coverage.csv", coverage, coverage_fields)
    write("source-manifest.csv", manifest_rows, manifest_fields)
    write("issue-metadata.csv", [{
        "mode": mode, "target_date": day, "target_utc_s": target,
        "issue_cutoff_utc_s": cutoff, "data_cutoff_utc_s": data_cutoff,
        "issue_lead_seconds": target - data_cutoff, "issued_at_utc": issued,
        "market_capture_mode": market_capture_mode,
        "hrrr_last_modified_utc": hrrr_published.isoformat().replace("+00:00", "Z"),
        "hrrr_cutoff_margin_seconds": int(data_cutoff - hrrr_published.timestamp()),
        "city_count": len(CITIES), "fresh_mark_contracts": len(marks),
        "executable_quotes": 0, "executable_positions": 0,
    }], ["mode", "target_date", "target_utc_s", "issue_cutoff_utc_s",
          "data_cutoff_utc_s", "issue_lead_seconds", "issued_at_utc", "market_capture_mode",
          "hrrr_last_modified_utc", "hrrr_cutoff_margin_seconds", "city_count",
          "fresh_mark_contracts", "executable_quotes", "executable_positions"])
    print(f"C022 {mode}: {len(observation_rows)} point-in-time observations, "
          f"{len(hrrr_rows)} HRRR forecasts, {len(marks)} transaction marks; "
          f"executable quotes=0, positions=0")


if __name__ == "__main__":
    main()
