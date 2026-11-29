#!/usr/bin/env python3
"""Issue a target-blind C022 fixed-hour forecast and transaction-mark comparison.

This script deliberately has no settlement-outcome input. It uses only the
frozen train/calibration residuals, target-day observations published by the
issue cutoff, the point-in-time HRRR forecast, and pre-cutoff paired trades.
"""
import argparse
import csv
import datetime as dt
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import carousel


CITIES = ("las_vegas", "miami", "los_angeles", "new_york_city", "san_francisco")
TRAIN = set(carousel.TRAIN)
CAL = set(carousel.CAL)
UTC = dt.timezone.utc


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def target_epoch(day):
    parsed = dt.datetime.strptime(day, "%Y%m%d").date()
    return int(dt.datetime.combine(parsed, dt.time(19), UTC).timestamp())


def historical_cases(rows, dates):
    """Rebuild only train/cal cases; never load test labels into this path."""
    by_city = defaultdict(list)
    for source in rows:
        if source["local_date"] not in dates:
            continue
        row = dict(source)
        for key in ("valid_utc_s", "published_utc_s", "F_rounded"):
            row[key] = int(row[key])
        by_city[row["city"]].append(row)
    cases = []
    for city, observations in by_city.items():
        observations.sort(key=lambda r: r["valid_utc_s"])
        for day in sorted(dates):
            target = target_epoch(day)
            labels = [r for r in observations
                      if r["local_date"] == day and r["valid_utc_s"] == target]
            if len(labels) != 1:
                raise ValueError(f"expected one historical label for {city} {day}; found {len(labels)}")
            cutoff = target - 1800
            eligible = [r for r in observations
                        if r["local_date"] == day
                        and r["valid_utc_s"] < target
                        and r["published_utc_s"] <= cutoff]
            eligible.sort(key=lambda r: r["valid_utc_s"])
            if len(eligible) < 6:
                raise ValueError(f"need six point-in-time observations for {city} {day}")
            point = {"persistence": float(eligible[-1]["F_rounded"])}
            for count, name in ((3, "trend3"), (6, "trend6")):
                points = [(r["valid_utc_s"], float(r["F_rounded"]))
                          for r in eligible[-count:]]
                point[name] = carousel.fit_line(points, target)
            cases.append({"city": city, "date": day, "actual": labels[0]["F_rounded"],
                          "point": point})
    if len([c for c in cases if c["date"] in TRAIN]) != 20:
        raise ValueError("frozen train partition must contain 20 city-days")
    if len([c for c in cases if c["date"] in CAL]) != 15:
        raise ValueError("frozen calibration partition must contain 15 city-days")
    if set(c["city"] for c in cases) != set(CITIES):
        raise ValueError("historical residual data must cover all five locked cities")
    return cases


def parse_mark_time_ns(value):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", required=True)
    parser.add_argument("--target-observations", required=True)
    parser.add_argument("--historical-hrrr", required=True)
    parser.add_argument("--target-hrrr", required=True)
    parser.add_argument("--marks", required=True)
    parser.add_argument("--target-date", required=True, help="YYYYMMDD")
    parser.add_argument("--out", required=True)
    parser.add_argument("--issued-at-utc", default="")
    parser.add_argument("--allow-historical-test", action="store_true")
    args = parser.parse_args()

    day = args.target_date
    dt.datetime.strptime(day, "%Y%m%d")
    target = target_epoch(day)
    cutoff = target - 1800
    if not args.allow_historical_test and day <= "20261127":
        raise ValueError("production forecasts must be later than the frozen retrospective cohort")
    if args.allow_historical_test:
        mode = "historical_dry_run_not_a_prospective_forecast"
        issued = "NOT_ISSUED"
        issue_epoch = cutoff
    else:
        mode = "prospective_issue"
        if not args.issued_at_utc:
            raise ValueError("prospective mode requires the recorded issue timestamp")
        issue_dt = dt.datetime.fromisoformat(args.issued_at_utc.replace("Z", "+00:00")).astimezone(UTC)
        if issue_dt.timestamp() > cutoff - 300:
            raise ValueError("issue must begin at least three minutes before the locked cutoff")
        if issue_dt.timestamp() < target - 6 * 3600:
            raise ValueError("the same-day 12Z HRRR +7 forecast is not yet eligible")
        issued = issue_dt.isoformat().replace("+00:00", "Z")

    data_cutoff = int(issue_dt.timestamp()) if mode == "prospective_issue" else cutoff

    history_rows = read_csv(args.history)
    residual_cases = historical_cases(history_rows, TRAIN | CAL)
    train = [c for c in residual_cases if c["date"] in TRAIN]
    cal = [c for c in residual_cases if c["date"] in CAL]

    model_residuals = {}
    model_calibration = {}
    for model in carousel.MODELS:
        model_residuals[model] = [
            c["actual"] - c["point"][model] for c in train
        ]
        model_calibration[model] = sum(
            c["actual"] - c["point"][model] for c in cal
        ) / len(cal)

    historical_hrrr = {(r["city"], r["local_date"]): r
                       for r in read_csv(args.historical_hrrr)
                       if r["local_date"] in TRAIN | CAL}
    if len(historical_hrrr) != 35:
        raise ValueError(f"expected 35 train/cal HRRR city-days, found {len(historical_hrrr)}")
    hrrr_residuals = []
    hrrr_calibration = []
    for c in train:
        r = historical_hrrr[(c["city"], c["date"])]
        hrrr_residuals.append(float(r["actual_f"]) - float(r["forecast_f"]))
    for c in cal:
        r = historical_hrrr[(c["city"], c["date"])]
        hrrr_calibration.append(float(r["actual_f"]) - float(r["forecast_f"]))
    model_residuals["HRRR_12z_f07"] = hrrr_residuals
    model_calibration["HRRR_12z_f07"] = sum(hrrr_calibration) / len(hrrr_calibration)

    target_rows = [r for r in read_csv(args.target_observations)
                   if r["local_date"] == day]
    by_city = defaultdict(list)
    for r in target_rows:
        row = dict(r)
        for key in ("valid_utc_s", "published_utc_s", "F_rounded"):
            row[key] = int(row[key])
        if row["valid_utc_s"] < target and row["published_utc_s"] <= data_cutoff:
            by_city[row["city"]].append(row)

    points = {}
    feature_meta = {}
    for city in CITIES:
        eligible = sorted(by_city[city], key=lambda r: r["valid_utc_s"])
        if len(eligible) < 6:
            raise ValueError(f"{city}: only {len(eligible)} observations available by cutoff")
        if len({r["valid_utc_s"] for r in eligible}) != len(eligible):
            raise ValueError(f"{city}: duplicate valid observation")
        city_points = {"persistence": float(eligible[-1]["F_rounded"])}
        for count, name in ((3, "trend3"), (6, "trend6")):
            sample = [(r["valid_utc_s"], float(r["F_rounded"]))
                      for r in eligible[-count:]]
            city_points[name] = carousel.fit_line(sample, target)
        points[city] = city_points
        feature_meta[city] = {
            "eligible_observations": len(eligible),
            "latest_feature_valid_utc_s": eligible[-1]["valid_utc_s"],
            "latest_feature_published_utc_s": eligible[-1]["published_utc_s"],
        }

    hrrr_target_rows = [r for r in read_csv(args.target_hrrr)
                        if r["local_date"] == day]
    if len(hrrr_target_rows) != 5 or {r["city"] for r in hrrr_target_rows} != set(CITIES):
        raise ValueError("target HRRR input must contain exactly one row for each locked city")
    hrrr_points = {}
    for row in hrrr_target_rows:
        if row["model_cycle_utc"] != f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00:00Z":
            raise ValueError(f"{row['city']}: wrong HRRR cycle")
        if row["valid_utc"] != f"{day[:4]}-{day[4:6]}-{day[6:]}T19:00:00Z":
            raise ValueError(f"{row['city']}: wrong HRRR valid time")
        hrrr_points[row["city"]] = float(row["forecast_f"])

    distributions = {}
    forecast_rows = []
    for city in CITIES:
        for model in (*carousel.MODELS, "HRRR_12z_f07"):
            point = hrrr_points[city] if model == "HRRR_12z_f07" else points[city][model]
            residuals = model_residuals[model]
            center = sum(residuals) / len(residuals)
            centered = [r - center for r in residuals]
            for variant, offset, draws in (
                ("base", 0.0, carousel.empirical_distribution(point, residuals)),
                ("calibrated", model_calibration[model],
                 carousel.empirical_distribution(point, centered, model_calibration[model])),
            ):
                distributions[(city, model, variant)] = draws
                forecast_rows.append({
                    "city": city, "local_date": day, "target_utc_s": target,
                    "issue_cutoff_utc_s": cutoff, "data_cutoff_utc_s": data_cutoff,
                    "issue_lead_seconds": target - data_cutoff, "issued_at_utc": issued,
                    "model": model, "variant": variant,
                    "raw_point_f": f"{point:.8f}",
                    "distribution_mean_f": f"{sum(draws)/len(draws):.8f}",
                    "median_f": carousel.quantile(draws, .50),
                    "interval50_low": carousel.quantile(draws, .25),
                    "interval50_high": carousel.quantile(draws, .75),
                    "interval80_low": carousel.quantile(draws, .10),
                    "interval80_high": carousel.quantile(draws, .90),
                    "residual_samples": len(draws),
                    **feature_meta[city],
                })

    marks = []
    for row in read_csv(args.marks):
        if row["city"] not in CITIES or row["target_utc_s"] != str(target):
            continue
        if int(row["lead_minutes"]) != 30:
            continue
        mark_time_ns = parse_mark_time_ns(row["mark_time"])
        age_ns = cutoff * 1_000_000_000 - mark_time_ns
        if age_ns < 0 or age_ns > 1800 * 1_000_000_000:
            continue
        age = age_ns // 1_000_000_000
        yes, no = float(row["yes_mark"]), float(row["no_mark"])
        if not (0 < yes < 1 and 0 < no < 1 and abs(yes + no - 1) < 1e-9):
            raise ValueError(f"invalid paired transaction mark for {row['contract']}")
        marks.append({**row, "mark_age_seconds": int(age)})

    threshold_rows = []
    for (city, model, variant), draws in distributions.items():
        for strike in range(-50, 141):
            threshold_rows.append({
                "city": city, "local_date": day, "target_utc_s": target,
                "data_cutoff_utc_s": data_cutoff, "issue_lead_seconds": target - data_cutoff,
                "model": model, "variant": variant, "strike_f": strike,
                "model_yes_probability": f"{carousel.market_probability(draws, strike):.8f}",
            })

    probability_rows = []
    for mark in marks:
        strike = int(mark["strike_f"])
        for model in (*carousel.MODELS, "HRRR_12z_f07"):
            for variant in ("base", "calibrated"):
                draws = distributions[(mark["city"], model, variant)]
                p = carousel.market_probability(draws, strike)
                yes, no = float(mark["yes_mark"]), float(mark["no_mark"])
                for fee in (0.0, 0.02):
                    yes_edge = p - yes - fee
                    no_edge = (1.0 - p) - no - fee
                    side = "YES" if yes_edge >= no_edge else "NO"
                    edge = max(yes_edge, no_edge)
                    probability_rows.append({
                        "city": mark["city"], "local_date": day,
                        "model": model, "variant": variant,
                        "contract": mark["contract"], "strike_f": strike,
                        "model_yes_probability": f"{p:.8f}",
                        "transaction_yes_mark": f"{yes:.2f}",
                        "transaction_no_mark": f"{no:.2f}",
                        "mark_age_seconds": mark["mark_age_seconds"],
                        "fee_per_contract": f"{fee:.2f}",
                        "candidate_side": side,
                        "transaction_proxy_edge": f"{edge:.6f}",
                        "candidate_threshold_passed": edge >= 0.05,
                        "status": "transaction_proxy_only_not_executable",
                        "executable_positions": 0,
                    })

    signal_rows = []
    for model in (*carousel.MODELS, "HRRR_12z_f07"):
        for variant in ("base", "calibrated"):
            for city in CITIES:
                for fee in (0.0, 0.02):
                    candidates = [r for r in probability_rows
                                  if r["city"] == city and r["model"] == model
                                  and r["variant"] == variant
                                  and float(r["fee_per_contract"]) == fee
                                  and r["candidate_threshold_passed"]]
                    best = max(candidates, key=lambda r: float(r["transaction_proxy_edge"])) if candidates else None
                    signal_rows.append({
                        "city": city, "local_date": day, "model": model,
                        "variant": variant, "fee_per_contract": f"{fee:.2f}",
                        "contract": "" if best is None else best["contract"],
                        "strike_f": "" if best is None else best["strike_f"],
                        "side": "" if best is None else best["candidate_side"],
                        "transaction_proxy_edge": "" if best is None else best["transaction_proxy_edge"],
                        "status": "transaction_proxy_candidate_not_executable" if best else "abstain_no_qualifying_proxy_edge",
                        "executable_positions": 0,
                    })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "forecasts.csv", forecast_rows, list(forecast_rows[0]))
    write_csv(out / "threshold-probabilities.csv", threshold_rows, [
        "city", "local_date", "target_utc_s", "data_cutoff_utc_s",
        "issue_lead_seconds", "model", "variant", "strike_f", "model_yes_probability",
    ])
    probability_fields = [
        "city", "local_date", "model", "variant", "contract", "strike_f",
        "model_yes_probability", "transaction_yes_mark", "transaction_no_mark",
        "mark_age_seconds", "fee_per_contract", "candidate_side",
        "transaction_proxy_edge", "candidate_threshold_passed", "status",
        "executable_positions",
    ]
    write_csv(out / "contract-probabilities.csv", probability_rows, probability_fields)
    signal_fields = [
        "city", "local_date", "model", "variant", "fee_per_contract", "contract",
        "strike_f", "side", "transaction_proxy_edge", "status", "executable_positions",
    ]
    write_csv(out / "proxy-signals.csv", signal_rows, signal_fields)
    metadata = [{
        "mode": mode, "target_date": day, "target_utc_s": target,
        "issue_cutoff_utc_s": cutoff, "data_cutoff_utc_s": data_cutoff,
        "issue_lead_seconds": target - data_cutoff, "issued_at_utc": issued,
        "history_sha256": digest(args.history),
        "target_observations_sha256": digest(args.target_observations),
        "historical_hrrr_sha256": digest(args.historical_hrrr),
        "target_hrrr_sha256": digest(args.target_hrrr),
        "marks_sha256": digest(args.marks),
        "model_variants": 8, "cities": 5, "threshold_min_f": -50,
        "threshold_max_f": 140,
        "prospective_script_sha256": digest(__file__),
        "carousel_sha256": digest(carousel.__file__),
        "executable_positions": 0,
    }]
    write_csv(out / "run-metadata.csv", metadata, list(metadata[0]))
    print(f"C022 {mode}: {len(forecast_rows)} forecast distributions, "
          f"{len(threshold_rows)} locked strike probabilities, "
          f"{len(probability_rows)} transaction-mark comparisons, "
          f"{len(signal_rows)} proxy signal rows; executable positions=0")


if __name__ == "__main__":
    main()
