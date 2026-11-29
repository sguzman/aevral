#!/usr/bin/env python3
"""Capture the final pre-cutoff ForecastEx paired-trade marks after cutoff.

The forecast package must already be immutably committed. This script never
changes it; it writes only into that date's market-evaluation subdirectory.
"""
import argparse
import csv
import datetime as dt
import hashlib
import re
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from pathlib import Path


UTC = dt.timezone.utc
PAIRS_BASE = "https://forecastex-public-data.s3.amazonaws.com/pairs"
CITIES = {"LAS": "las_vegas", "MIA": "miami", "LAX": "los_angeles",
          "LGA": "new_york_city", "SFO": "san_francisco"}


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


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def request(url, method="GET", max_bytes=25_000_000):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "aevral-C022/1.0"})
    with urllib.request.urlopen(req, timeout=90) as response:
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError(f"response exceeds {max_bytes} bytes: {url}")
        return body, response.headers, response.status


def read_one(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"expected exactly one metadata row in {path}")
    return rows[0]


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-date", required=True, help="YYYYMMDD")
    parser.add_argument("--issue-dir", required=True)
    parser.add_argument("--historical-test", action="store_true",
                        help="historical CI only; never label the result prospective")
    args = parser.parse_args()

    day = args.target_date
    dt.datetime.strptime(day, "%Y%m%d")
    target_dt = dt.datetime.combine(dt.datetime.strptime(day, "%Y%m%d").date(),
                                    dt.time(19), UTC)
    cutoff_dt = target_dt - dt.timedelta(minutes=30)
    target, cutoff = int(target_dt.timestamp()), int(cutoff_dt.timestamp())
    now = dt.datetime.now(UTC)
    if not args.historical_test and now.timestamp() < cutoff:
        raise ValueError("market marks can only be captured after the 12:30 CT cutoff")

    issue_dir = Path(args.issue_dir)
    evidence = issue_dir / "EVIDENCE.sha256"
    if not evidence.exists():
        raise ValueError("locked forecast evidence is missing")
    import subprocess
    subprocess.run(["sha256sum", "-c", "EVIDENCE.sha256"], cwd=issue_dir, check=True)
    issue = read_one(issue_dir / "issue-metadata.csv")
    forecast = read_one(issue_dir / "run-metadata.csv")
    if args.historical_test:
        expected_mode = "historical_dry_run_not_a_prospective_forecast"
        if issue["mode"] != expected_mode or forecast["mode"] != expected_mode:
            raise ValueError("historical market-capture test requires a non-prospective dry-run package")
    else:
        if issue["mode"] != "prospective_issue" or issue["market_capture_mode"] != "deferred_until_after_cutoff":
            raise ValueError("forecast package was not issued with the deferred-market protocol")
        if forecast["mode"] != "prospective_issue":
            raise ValueError("forecast package is not a prospective issue")
        issued = dt.datetime.fromisoformat(issue["issued_at_utc"].replace("Z", "+00:00")).astimezone(UTC)
        if issued.timestamp() > cutoff - 300:
            raise ValueError("forecast was not locked at least five minutes before cutoff")
    if int(issue["target_utc_s"]) != target:
        raise ValueError("forecast package target mismatch")

    out = issue_dir / "market-evaluation"
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to overwrite market evaluation: {out}")
    out.mkdir(parents=True, exist_ok=True)

    date_code = f"{day[4:6]}{day[6:8]}{day[2:4]}13"
    url = f"{PAIRS_BASE}/pairs_{day}.csv"
    _, head, status = request(url, method="HEAD", max_bytes=1)
    if status != 200 or not head.get("Last-Modified"):
        raise ValueError("paired-trade archive lacks a usable Last-Modified header")
    last_modified = parsedate_to_datetime(head["Last-Modified"]).astimezone(UTC)
    if last_modified.timestamp() < cutoff:
        raise ValueError("paired-trade archive has not refreshed through the cutoff; retry later")

    body, headers, status = request(url)
    if status != 200:
        raise ValueError(f"paired-trade archive returned HTTP {status}")
    reader = csv.DictReader(body.decode("utf-8-sig").splitlines())
    expected = ["pair_id", "event_contract", "expiration_date", "quantity",
                "yes_price", "no_price", "pair_time"]
    if reader.fieldnames != expected:
        raise ValueError(f"unexpected paired-trade schema: {reader.fieldnames}")

    pattern = re.compile(rf"^HRU(LAS|MIA|LAX|LGA|SFO)_{date_code}_(-?\d+)$")
    best = {}
    cutoff_ns = cutoff * 1_000_000_000
    for row in reader:
        match = pattern.fullmatch(row["event_contract"])
        if not match:
            continue
        expiry = dt.datetime.fromisoformat(row["expiration_date"]).astimezone(UTC)
        if int(expiry.timestamp()) != target:
            raise ValueError(f"unexpected expiry for {row['event_contract']}")
        pair_ns = iso_epoch_ns(row["pair_time"])
        age_ns = cutoff_ns - pair_ns
        if age_ns < 0 or age_ns > 1800 * 1_000_000_000:
            continue
        yes, no = float(row["yes_price"]), float(row["no_price"])
        if abs(yes + no - 1.0) > 1e-9 or not (0 < yes < 1 and 0 < no < 1):
            raise ValueError(f"invalid paired prices for {row['event_contract']}")
        if int(row["quantity"]) < 1:
            raise ValueError(f"invalid pair quantity for {row['event_contract']}")
        key = row["event_contract"]
        candidate = (pair_ns, row["pair_id"], row, CITIES[match.group(1)], int(match.group(2)))
        if key not in best or candidate[:2] > best[key][:2]:
            best[key] = candidate

    marks = []
    for pair_ns, _, row, city, strike in sorted(best.values(), key=lambda x: (x[3], x[4])):
        marks.append({
            "contract": row["event_contract"], "city": city,
            "target_utc_s": target, "strike_f": strike, "lead_minutes": 30,
            "mark_time": row["pair_time"],
            "mark_age_seconds": (cutoff_ns - pair_ns) // 1_000_000_000,
            "yes_mark": row["yes_price"], "no_mark": row["no_price"],
            "pair_id": row["pair_id"],
        })

    coverage = []
    for city in CITIES.values():
        city_marks = [r for r in marks if r["city"] == city]
        coverage.append({
            "city": city, "target_date": day,
            "contracts_with_fresh_marks": len(city_marks),
            "latest_mark_time": max((r["mark_time"] for r in city_marks), default=""),
            "status": "marks_available" if city_marks else "no_fresh_transaction_mark",
        })
    manifest = [{
        "source": "forecastex-paired-transaction-archive", "url": url,
        "http_status": status, "bytes": len(body), "sha256": sha256(body),
        "last_modified_utc": last_modified.isoformat().replace("+00:00", "Z"),
        "fetched_at_utc": now.isoformat().replace("+00:00", "Z"),
        "target_utc_s": target, "cutoff_utc_s": cutoff,
        "published_after_cutoff": True,
        "quotes_available": False, "executable_positions": 0,
    }, {
        "source": "market-capture-script", "url": "campaigns/022-weather-market-edge/capture-market-marks.py",
        "http_status": "", "bytes": Path(__file__).stat().st_size,
        "sha256": sha256(Path(__file__).read_bytes()),
        "last_modified_utc": "", "fetched_at_utc": now.isoformat().replace("+00:00", "Z"),
        "target_utc_s": target, "cutoff_utc_s": cutoff,
        "published_after_cutoff": "", "quotes_available": False, "executable_positions": 0,
    }]
    write_csv(out / "marks.csv", marks, [
        "contract", "city", "target_utc_s", "strike_f", "lead_minutes",
        "mark_time", "mark_age_seconds", "yes_mark", "no_mark", "pair_id",
    ])
    write_csv(out / "market-coverage.csv", coverage, [
        "city", "target_date", "contracts_with_fresh_marks", "latest_mark_time", "status",
    ])
    write_csv(out / "source-manifest.csv", manifest, list(manifest[0]))
    print(f"C022 post-cutoff market capture: {len(marks)} fresh paired transaction marks; "
          f"archive Last-Modified={last_modified.isoformat()}; executable quotes=0")


if __name__ == "__main__":
    main()
