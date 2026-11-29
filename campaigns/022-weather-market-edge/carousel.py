#!/usr/bin/env python3
"""Run the frozen, standard-library C022 fixed-hour physical model carousel."""
import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


TRAIN = {f"202611{d:02d}" for d in range(16, 20)}
CAL = {f"202611{d:02d}" for d in range(20, 23)}
TEST = {f"202611{d:02d}" for d in range(23, 28)}
MODELS = ("persistence", "trend3", "trend6")
EPS = 1e-6


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def round_away(x):
    return math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)


def fit_line(points, target):
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in points) / den if den else 0.0
    return my + slope * (target - mx)


def make_cases(observations):
    by_city = defaultdict(list)
    for row in observations:
        row = dict(row)
        for key in ("valid_utc_s", "published_utc_s", "F_rounded"):
            row[key] = int(row[key])
        by_city[row["city"]].append(row)
    cases = []
    for city, rows in by_city.items():
        rows.sort(key=lambda r: r["valid_utc_s"])
        for day in sorted(TRAIN | CAL | TEST):
            target = int(datetime(2026, 11, int(day[-2:]), 19, tzinfo=timezone.utc).timestamp())
            target_rows = [r for r in rows if r["local_date"] == day and r["valid_utc_s"] == target]
            if len(target_rows) != 1:
                raise ValueError(f"expected one target row for {city} {day}, found {len(target_rows)}")
            cutoff = target - 1800
            eligible = [r for r in rows if r["local_date"] == day and r["valid_utc_s"] < target and r["published_utc_s"] <= cutoff]
            eligible.sort(key=lambda r: r["valid_utc_s"])
            if not eligible:
                raise ValueError(f"no published predictor for {city} {day}")
            point = {"persistence": float(eligible[-1]["F_rounded"])}
            for count, name in ((3, "trend3"), (6, "trend6")):
                if len(eligible) < count:
                    raise ValueError(f"need {count} eligible observations for {city} {day}")
                points = [(r["valid_utc_s"], float(r["F_rounded"])) for r in eligible[-count:]]
                point[name] = fit_line(points, target)
            cases.append({"city": city, "date": day, "target": target,
                          "actual": int(target_rows[0]["F_rounded"]),
                          "cutoff": cutoff, "n_features": len(eligible),
                          "latest_feature_pub": eligible[-1]["published_utc_s"],
                          "latest_feature_valid": eligible[-1]["valid_utc_s"],
                          "point": point})
    if len(cases) != 60:
        raise ValueError(f"expected 60 city-days; found {len(cases)}")
    return cases


def empirical_distribution(point, residuals, offset=0.0):
    return [round_away(point + offset + residual) for residual in residuals]


def quantile(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]


def distribution_scores(draws, actual):
    counts = defaultdict(int)
    for value in draws:
        counts[value] += 1
    n = len(draws)
    logloss = -math.log(max(EPS, counts[actual] / n))
    low, high = min(draws + [actual]) - 1, max(draws + [actual])
    crps = 0.0
    for strike in range(low, high + 1):
        pred = sum(value > strike for value in draws) / n
        truth = float(actual > strike)
        crps += (pred - truth) ** 2
    return logloss, crps


def threshold_brier(draws, actual):
    low, high = min(draws + [actual]) - 1, max(draws + [actual])
    return sum((market_probability(draws, strike) - float(actual > strike)) ** 2
               for strike in range(low, high + 1)) / (high - low + 1)


def market_probability(draws, strike):
    return sum(value > strike for value in draws) / len(draws)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", required=True)
    parser.add_argument("--marks", required=True)
    parser.add_argument("--outcomes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = make_cases(read_csv(args.observations))
    train = [c for c in cases if c["date"] in TRAIN]
    cal = [c for c in cases if c["date"] in CAL]
    test = [c for c in cases if c["date"] in TEST]
    if (len(train), len(cal), len(test)) != (20, 15, 25):
        raise ValueError("frozen split counts violated")

    residuals = {}
    offsets = {}
    for model in MODELS:
        residuals[model] = [c["actual"] - c["point"][model] for c in train]
        offsets[model] = sum(c["actual"] - c["point"][model] for c in cal) / len(cal)

    # Index only fully payout-verified outcomes and the frozen 30-minute marks.
    outcomes = {r["contract"]: int(r["yes_outcome"]) for r in read_csv(args.outcomes)}
    marks = [r for r in read_csv(args.marks) if int(r["lead_minutes"]) == 30]
    cases_by_key = {(c["city"], str(c["target"])): c for c in test}
    market_rows = []
    for mark in marks:
        if mark["contract"] not in outcomes:
            continue
        key = (mark["city"], mark["target_utc_s"])
        case = cases_by_key.get(key)
        if not case:
            continue
        strike = int(mark["strike_f"])
        y = outcomes[mark["contract"]]
        for model in MODELS:
            centered = [r - sum(residuals[model]) / len(residuals[model]) for r in residuals[model]]
            draws = empirical_distribution(case["point"][model], centered, offsets[model])
            p = market_probability(draws, strike)
            no_mark = float(mark["no_mark"])
            market_rows.append({"city": case["city"], "date": case["date"], "model": model,
                                "contract": mark["contract"], "strike_f": strike,
                                "outcome": y, "model_yes_probability": p,
                                "transaction_yes_mark": float(mark["yes_mark"]),
                                "transaction_no_mark": no_mark,
                                "pair_id": mark["pair_id"]})

    pred_rows, metric_rows = [], []
    for model in MODELS:
        train_center = sum(residuals[model]) / len(residuals[model])
        for c in test:
            for variant, offset, resid in (("base", 0.0, residuals[model]),
                                           ("calibrated", offsets[model], [r - train_center for r in residuals[model]])):
                draws = empirical_distribution(c["point"][model], resid, offset)
                previous = 1.0
                for strike in range(min(draws) - 2, max(draws) + 2):
                    probability = market_probability(draws, strike)
                    if probability > previous + 1e-12:
                        raise ValueError(f"non-monotone threshold probabilities: {model} {c['city']} {c['date']}")
                    previous = probability
                pmean = sum(draws) / len(draws)
                ll, crps = distribution_scores(draws, c["actual"])
                pred_rows.append({"city": c["city"], "local_date": c["date"], "target_utc_s": c["target"],
                                  "issue_cutoff_utc_s": c["cutoff"], "latest_feature_valid_utc_s": c["latest_feature_valid"],
                                  "latest_feature_published_utc_s": c["latest_feature_pub"], "feature_count": c["n_features"],
                                  "model": model, "variant": variant, "point_f": f"{pmean:.6f}",
                                  "actual_f": c["actual"], "log_loss": f"{ll:.8f}", "crps_f": f"{crps:.8f}",
                                  "threshold_brier": f"{threshold_brier(draws, c['actual']):.8f}",
                                  "interval50_low": quantile(draws, .25), "interval50_high": quantile(draws, .75),
                                  "interval80_low": quantile(draws, .10), "interval80_high": quantile(draws, .90)})

    # Physical metrics aggregate one row per city-day; market thresholds are
    # first averaged inside each city-day to avoid treating strikes as iid.
    for model in MODELS:
        for variant in ("base", "calibrated"):
            rows = [r for r in pred_rows if r["model"] == model and r["variant"] == variant]
            metric_rows.append({"model": model, "variant": variant, "test_city_days": len(rows),
                                "mae_f": f"{sum(abs(float(r['point_f'])-r['actual_f']) for r in rows)/len(rows):.6f}",
                                "log_loss": f"{sum(float(r['log_loss']) for r in rows)/len(rows):.8f}",
                                "crps_f": f"{sum(float(r['crps_f']) for r in rows)/len(rows):.8f}",
                                "threshold_brier": f"{sum(float(r['threshold_brier']) for r in rows)/len(rows):.8f}",
                                "coverage50": f"{sum(r['interval50_low'] <= r['actual_f'] <= r['interval50_high'] for r in rows)/len(rows):.6f}",
                                "coverage80": f"{sum(r['interval80_low'] <= r['actual_f'] <= r['interval80_high'] for r in rows)/len(rows):.6f}"})

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(pred_rows)
    with open(out / "physical-metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(metric_rows)

    event_scores = defaultdict(lambda: defaultdict(list))
    for r in market_rows:
        y = int(r["outcome"])
        for label, prob in (("model", r["model_yes_probability"]), ("transaction_mark", r["transaction_yes_mark"])):
            key = (r["model"], r["city"], r["date"], label)
            event_scores[key]["brier"].append((prob - y) ** 2)
            event_scores[key]["log_loss"].append(-math.log(max(EPS, prob if y else 1 - prob)))
    aggregate = defaultdict(list)
    detail = []
    for (model, city, day, label), scores in sorted(event_scores.items()):
        row = {"model": model, "city": city, "local_date": day, "source": label,
               "contracts": len(scores["brier"]), "brier": sum(scores["brier"]) / len(scores["brier"]),
               "log_loss": sum(scores["log_loss"]) / len(scores["log_loss"])}
        detail.append(row)
        aggregate[(model, label)].append(row)
    market_metrics = []
    for (model, label), rows in sorted(aggregate.items()):
        market_metrics.append({"model": model, "source": label, "city_days": len(rows),
                               "contracts": sum(r["contracts"] for r in rows),
                               "event_mean_brier": f"{sum(r['brier'] for r in rows)/len(rows):.8f}",
                               "event_mean_log_loss": f"{sum(r['log_loss'] for r in rows)/len(rows):.8f}"})

    calibration_buckets = defaultdict(list)
    seen_market = set()
    for r in market_rows:
        y = int(r["outcome"])
        for source, probability in (("calibrated_model", r["model_yes_probability"]),
                                    ("transaction_mark", r["transaction_yes_mark"])):
            if source == "transaction_mark" and r["contract"] in seen_market:
                continue
            bucket = min(9, int(probability * 10))
            calibration_buckets[(r["model"] if source == "calibrated_model" else "all", source, bucket)].append(
                (r["city"], r["date"], probability, y))
        seen_market.add(r["contract"])
    calibration_rows = []
    for (model, source, bucket), rows in sorted(calibration_buckets.items()):
        calibration_rows.append({"model": model, "source": source, "bin_lower": f"{bucket/10:.1f}",
                                 "bin_upper": f"{(bucket+1)/10:.1f}", "contracts": len(rows),
                                 "city_days": len({(r[0], r[1]) for r in rows}),
                                 "mean_probability": f"{sum(r[2] for r in rows)/len(rows):.8f}",
                                 "observed_frequency": f"{sum(r[3] for r in rows)/len(rows):.8f}"})

    # Trade-price sensitivity only: a paired transaction price is not an ask
    # and never creates a simulated position or fill claim.
    sensitivity = []
    for model in MODELS:
        for fee in (0.0, 0.02):
            by_event = defaultdict(list)
            for r in market_rows:
                if r["model"] != model:
                    continue
                p, y = r["model_yes_probability"], int(r["outcome"])
                yes_edge = p - r["transaction_yes_mark"] - fee
                no_edge = (1 - p) - r["transaction_no_mark"] - fee
                if yes_edge >= no_edge:
                    side, edge, price, win = "YES", yes_edge, r["transaction_yes_mark"], y
                else:
                    side, edge, price, win = "NO", no_edge, r["transaction_no_mark"], 1 - y
                if edge >= 0.05:
                    by_event[(r["city"], r["date"])].append((edge, r["contract"], side, price, win))
            picks = []
            for event, options in by_event.items():
                edge, contract, side, price, win = max(options, key=lambda x: (x[0], x[1]))
                picks.append({"event": event, "edge": edge, "contract": contract,
                              "side": side, "price": price, "win": win})
            picks.sort(key=lambda p: (p["event"][1], p["event"][0]))
            pnl = [p["win"] - p["price"] - fee for p in picks]
            cumulative, peak, drawdown = 0.0, 0.0, 0.0
            for value in pnl:
                cumulative += value
                peak = max(peak, cumulative)
                drawdown = max(drawdown, peak - cumulative)
            sensitivity.append({"model": model, "fee_per_contract": f"{fee:.2f}",
                                "threshold_edge": "0.05", "source": "paired_transaction_proxy_not_quote",
                                "candidate_city_days": len(picks), "candidate_contracts": len(picks),
                                "sum_expected_value": f"{sum(p['edge'] for p in picks):.6f}",
                                "realized_pnl_sensitivity": f"{sum(pnl):.6f}",
                                "max_drawdown_sensitivity": f"{drawdown:.6f}",
                                "executable_positions": 0})
    for name, rows in (("market-event-scores.csv", detail), ("market-metrics.csv", market_metrics),
                       ("calibration-bins.csv", calibration_rows),
                       ("transaction-price-sensitivity.csv", sensitivity)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"physical_city_days train={len(train)} calibration={len(cal)} test={len(test)}")
    print(f"verified_test_marks lead30={len({r['contract'] for r in market_rows})} city_days={len({(r['city'],r['date']) for r in market_rows})}")
    print("executable_quotes=0 hypothetical_positions=0")
    for row in metric_rows:
        print("physical," + ",".join(str(row[k]) for k in ("model", "variant", "test_city_days", "mae_f", "log_loss", "crps_f", "threshold_brier", "coverage50", "coverage80")))
    for row in market_metrics:
        print("market," + ",".join(str(row[k]) for k in ("model", "source", "city_days", "contracts", "event_mean_brier", "event_mean_log_loss")))
    for row in sensitivity:
        print("sensitivity," + ",".join(str(row[k]) for k in ("model", "fee_per_contract", "candidate_city_days", "sum_expected_value", "realized_pnl_sensitivity", "max_drawdown_sensitivity", "executable_positions")))


if __name__ == "__main__":
    main()
