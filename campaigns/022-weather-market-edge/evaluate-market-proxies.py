#!/usr/bin/env python3
"""Evaluate post-cutoff transaction marks against the pre-cutoff locked curve."""
import argparse
import csv
import datetime as dt
import hashlib
import re
from pathlib import Path


UTC = dt.timezone.utc
MODELS = ("persistence", "trend3", "trend6", "HRRR_12z_f07")
VARIANTS = ("base", "calibrated")
CITIES = ("las_vegas", "miami", "los_angeles", "new_york_city", "san_francisco")


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast-dir", required=True)
    parser.add_argument("--market-dir", required=True)
    parser.add_argument("--historical-test", action="store_true",
                        help="accept only explicitly non-prospective CI dry-run packages")
    args = parser.parse_args()

    forecast_dir, market_dir = Path(args.forecast_dir), Path(args.market_dir)
    thresholds = read_csv(forecast_dir / "threshold-probabilities.csv")
    marks = read_csv(market_dir / "marks.csv")
    issue = read_csv(forecast_dir / "run-metadata.csv")
    expected_mode = ("historical_dry_run_not_a_prospective_forecast"
                     if args.historical_test else "prospective_issue")
    if len(issue) != 1 or issue[0]["mode"] != expected_mode:
        raise ValueError("forecast package mode does not match market-evaluation mode")
    target = int(issue[0]["target_utc_s"])
    cutoff = int(issue[0]["issue_cutoff_utc_s"])
    lookup = {}
    for row in thresholds:
        key = (row["city"], row["model"], row["variant"], int(row["strike_f"]))
        lookup[key] = float(row["model_yes_probability"])

    probability_rows = []
    for mark in marks:
        if mark["city"] not in CITIES or int(mark["target_utc_s"]) != target or int(mark["lead_minutes"]) != 30:
            raise ValueError(f"mark does not belong to locked target: {mark}")
        age_ns = cutoff * 1_000_000_000 - iso_epoch_ns(mark["mark_time"])
        if age_ns < 0 or age_ns > 1800 * 1_000_000_000:
            raise ValueError(f"mark is outside the locked 30-minute window: {mark['contract']}")
        strike = int(mark["strike_f"])
        yes, no = float(mark["yes_mark"]), float(mark["no_mark"])
        if abs(yes + no - 1.0) > 1e-9:
            raise ValueError(f"paired prices do not sum to one: {mark['contract']}")
        for model in MODELS:
            for variant in VARIANTS:
                key = (mark["city"], model, variant, strike)
                if key not in lookup:
                    raise ValueError(f"locked forecast lacks strike probability: {key}")
                p = lookup[key]
                for fee in (0.0, 0.02):
                    yes_edge = p - yes - fee
                    no_edge = (1.0 - p) - no - fee
                    side, edge = ("YES", yes_edge) if yes_edge >= no_edge else ("NO", no_edge)
                    probability_rows.append({
                        "city": mark["city"], "model": model, "variant": variant,
                        "contract": mark["contract"], "strike_f": strike,
                        "model_yes_probability": f"{p:.8f}",
                        "transaction_yes_mark": f"{yes:.2f}",
                        "transaction_no_mark": f"{no:.2f}",
                        "mark_age_seconds": age_ns // 1_000_000_000,
                        "fee_per_contract": f"{fee:.2f}",
                        "candidate_side": side,
                        "transaction_proxy_edge": f"{edge:.6f}",
                        "candidate_threshold_passed": edge >= 0.05,
                        "status": "transaction_proxy_only_not_executable",
                        "executable_positions": 0,
                    })

    signal_rows = []
    for model in MODELS:
        for variant in VARIANTS:
            for city in CITIES:
                for fee in (0.0, 0.02):
                    candidates = [r for r in probability_rows
                                  if r["city"] == city and r["model"] == model
                                  and r["variant"] == variant
                                  and float(r["fee_per_contract"]) == fee
                                  and r["candidate_threshold_passed"]]
                    best = max(candidates, key=lambda r: float(r["transaction_proxy_edge"])) if candidates else None
                    signal_rows.append({
                        "city": city, "model": model, "variant": variant,
                        "fee_per_contract": f"{fee:.2f}",
                        "contract": "" if best is None else best["contract"],
                        "strike_f": "" if best is None else best["strike_f"],
                        "side": "" if best is None else best["candidate_side"],
                        "transaction_proxy_edge": "" if best is None else best["transaction_proxy_edge"],
                        "status": "transaction_proxy_candidate_not_executable" if best else "abstain_no_qualifying_proxy_edge",
                        "executable_positions": 0,
                    })

    probability_fields = [
        "city", "model", "variant", "contract", "strike_f", "model_yes_probability",
        "transaction_yes_mark", "transaction_no_mark", "mark_age_seconds",
        "fee_per_contract", "candidate_side", "transaction_proxy_edge",
        "candidate_threshold_passed", "status", "executable_positions",
    ]
    signal_fields = [
        "city", "model", "variant", "fee_per_contract", "contract", "strike_f",
        "side", "transaction_proxy_edge", "status", "executable_positions",
    ]
    write_csv(market_dir / "contract-probabilities.csv", probability_rows, probability_fields)
    write_csv(market_dir / "proxy-signals.csv", signal_rows, signal_fields)
    metadata = [{
        "target_utc_s": target, "issue_cutoff_utc_s": cutoff,
        "forecast_curve_sha256": sha256(forecast_dir / "threshold-probabilities.csv"),
        "forecast_evidence_sha256": sha256(forecast_dir / "EVIDENCE.sha256"),
        "market_marks_sha256": sha256(market_dir / "marks.csv"),
        "contract_comparisons": len(probability_rows),
        "evaluator_script_sha256": sha256(__file__),
        "executable_quotes": 0, "executable_positions": 0,
    }]
    write_csv(market_dir / "evaluation-metadata.csv", metadata, list(metadata[0]))
    print(f"C022 market evaluation: {len(probability_rows)} transaction comparisons, "
          f"{len(signal_rows)} proxy signal rows; executable positions=0")


if __name__ == "__main__":
    main()
