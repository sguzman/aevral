#!/usr/bin/env python3
"""Score the frozen HRRR candidate on C022's 20/15/25 city-day partitions."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import carousel


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows to write for {path}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--forecasts", required=True)
    parser.add_argument("--parity", required=True)
    parser.add_argument("--marks", required=True)
    parser.add_argument("--outcomes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = carousel.make_cases(carousel.read_csv(args.observations))
    train = [c for c in cases if c["date"] in carousel.TRAIN]
    cal = [c for c in cases if c["date"] in carousel.CAL]
    test = [c for c in cases if c["date"] in carousel.TEST]
    if (len(train), len(cal), len(test)) != (20, 15, 25):
        raise ValueError("frozen C022 split counts violated")

    inventory = {r["target_date"].replace("-", ""): r
                 for r in carousel.read_csv(args.inventory)}
    parity_rows = carousel.read_csv(args.parity)
    if len(parity_rows) != 60 or any(r["parity"] != "match" for r in parity_rows):
        raise ValueError("HRRR scoring requires 60/60 exact RTMA grid-point parity rows")
    if len({(r["city"], r["local_date"]) for r in parity_rows}) != 60:
        raise ValueError("duplicate or missing RTMA parity city-days")

    forecast_rows = carousel.read_csv(args.forecasts)
    if len(forecast_rows) != 60 or len({(r["city"], r["local_date"]) for r in forecast_rows}) != 60:
        raise ValueError("HRRR scoring requires exactly 60 unique city-day forecasts")
    case_map = {(c["city"], c["date"]): c for c in cases}
    forecasts = {}
    for row in forecast_rows:
        key = (row["city"], row["local_date"])
        case = case_map.get(key)
        if case is None:
            raise ValueError(f"forecast outside the frozen dates: {key}")
        record = inventory[row["local_date"]]
        published = carousel.datetime.fromisoformat(record["last_modified_utc"].replace("Z", "+00:00"))
        if published.timestamp() > case["cutoff"]:
            raise ValueError(f"HRRR feature unavailable by cutoff for {key}")
        if row["valid_utc"] != f"{row['local_date'][:4]}-{row['local_date'][4:6]}-{row['local_date'][6:]}T19:00:00Z":
            raise ValueError(f"HRRR forecast valid time mismatch: {key}")
        if row["model_cycle_utc"] != f"{row['local_date'][:4]}-{row['local_date'][4:6]}-{row['local_date'][6:]}T12:00:00Z":
            raise ValueError(f"HRRR cycle mismatch: {key}")
        point = float(row["forecast_f"])
        forecasts[key] = {"point": point, "actual": case["actual"], "case": case}
        if abs(float(row["actual_f"]) - case["actual"]) > 1e-9:
            raise ValueError(f"settlement label mismatch for {key}")

    residuals = [c["actual"] - forecasts[(c["city"], c["date"])]["point"] for c in train]
    cal_offset = sum(c["actual"] - forecasts[(c["city"], c["date"])]["point"]
                     for c in cal) / len(cal)
    train_center = sum(residuals) / len(residuals)
    calibrated_residuals = [r - train_center for r in residuals]

    predictions = []
    draws_by_key = {}
    for c in test:
        key = (c["city"], c["date"])
        f = forecasts[key]["point"]
        for variant, offset, residual_set in (
            ("base", 0.0, residuals),
            ("calibrated", cal_offset, calibrated_residuals),
        ):
            draws = carousel.empirical_distribution(f, residual_set, offset)
            draws_by_key[(key, variant)] = draws
            ll, crps = carousel.distribution_scores(draws, c["actual"])
            predictions.append({"city": c["city"], "local_date": c["date"],
                                "target_utc_s": c["target"], "issue_cutoff_utc_s": c["cutoff"],
                                "model_cycle_utc": f"{c['date'][:4]}-{c['date'][4:6]}-{c['date'][6:]}T12:00:00Z",
                                "forecast_valid_utc": f"{c['date'][:4]}-{c['date'][4:6]}-{c['date'][6:]}T19:00:00Z",
                                "model": "HRRR_12z_f07", "variant": variant,
                                "point_f": f"{sum(draws)/len(draws):.8f}",
                                "actual_f": c["actual"], "log_loss": f"{ll:.8f}",
                                "crps_f": f"{crps:.8f}",
                                "threshold_brier": f"{carousel.threshold_brier(draws, c['actual']):.8f}",
                                "interval50_low": carousel.quantile(draws, .25),
                                "interval50_high": carousel.quantile(draws, .75),
                                "interval80_low": carousel.quantile(draws, .10),
                                "interval80_high": carousel.quantile(draws, .90)})

    physical = []
    for variant in ("base", "calibrated"):
        rows = [r for r in predictions if r["variant"] == variant]
        physical.append({"model": "HRRR_12z_f07", "variant": variant,
                         "test_city_days": len(rows),
                         "mae_f": f"{sum(abs(float(r['point_f'])-r['actual_f']) for r in rows)/len(rows):.8f}",
                         "log_loss": f"{sum(float(r['log_loss']) for r in rows)/len(rows):.8f}",
                         "crps_f": f"{sum(float(r['crps_f']) for r in rows)/len(rows):.8f}",
                         "threshold_brier": f"{sum(float(r['threshold_brier']) for r in rows)/len(rows):.8f}",
                         "coverage50": f"{sum(r['interval50_low'] <= r['actual_f'] <= r['interval50_high'] for r in rows)/len(rows):.6f}",
                         "coverage80": f"{sum(r['interval80_low'] <= r['actual_f'] <= r['interval80_high'] for r in rows)/len(rows):.6f}"})

    outcomes = {r["contract"]: int(r["yes_outcome"])
                for r in carousel.read_csv(args.outcomes)}
    marks = [r for r in carousel.read_csv(args.marks) if int(r["lead_minutes"]) == 30]
    market_events = defaultdict(lambda: {"model_brier": [], "model_log_loss": [],
                                         "mark_brier": [], "mark_log_loss": []})
    market_rows = []
    for mark in marks:
        if mark["contract"] not in outcomes:
            continue
        event = (mark["city"], mark["target_utc_s"])
        key = (mark["city"], mark["target_utc_s"])
        case = next((c for c in test if c["city"] == mark["city"]
                     and str(c["target"]) == mark["target_utc_s"]), None)
        if case is None:
            continue
        y = outcomes[mark["contract"]]
        strike = int(mark["strike_f"])
        draws = draws_by_key[((case["city"], case["date"]), "calibrated")]
        p = carousel.market_probability(draws, strike)
        market = float(mark["yes_mark"])
        market_events[("HRRR_12z_f07", event)]["model_brier"].append((p-y)**2)
        market_events[("HRRR_12z_f07", event)]["model_log_loss"].append(
            -math.log(max(carousel.EPS, p if y else 1-p)))
        market_events[("HRRR_12z_f07", event)]["mark_brier"].append((market-y)**2)
        market_events[("HRRR_12z_f07", event)]["mark_log_loss"].append(
            -math.log(max(carousel.EPS, market if y else 1-market)))
        market_rows.append({"city": case["city"], "local_date": case["date"],
                            "contract": mark["contract"], "strike_f": strike,
                            "outcome": y, "model_yes_probability": p,
                            "transaction_yes_mark": market,
                            "transaction_no_mark": float(mark["no_mark"]),
                            "pair_id": mark["pair_id"]})

    event_scores = []
    for (_, (city, target)), scores in sorted(market_events.items()):
        case = next(c for c in test if c["city"] == city and str(c["target"]) == target)
        event_scores.extend([
            {"model": "HRRR_12z_f07", "city": city, "local_date": case["date"],
             "source": "calibrated_model", "contracts": len(scores["model_brier"]),
             "brier": f"{sum(scores['model_brier'])/len(scores['model_brier']):.8f}",
             "log_loss": f"{sum(scores['model_log_loss'])/len(scores['model_log_loss']):.8f}"},
            {"model": "HRRR_12z_f07", "city": city, "local_date": case["date"],
             "source": "transaction_mark", "contracts": len(scores["mark_brier"]),
             "brier": f"{sum(scores['mark_brier'])/len(scores['mark_brier']):.8f}",
             "log_loss": f"{sum(scores['mark_log_loss'])/len(scores['mark_log_loss']):.8f}"},
        ])
    market_metrics = []
    for source in ("calibrated_model", "transaction_mark"):
        rows = [r for r in event_scores if r["source"] == source]
        if rows:
            market_metrics.append({"model": "HRRR_12z_f07", "source": source,
                                   "city_days": len(rows),
                                   "contracts": sum(r["contracts"] for r in rows),
                                   "event_mean_brier": f"{sum(float(r['brier']) for r in rows)/len(rows):.8f}",
                                   "event_mean_log_loss": f"{sum(float(r['log_loss']) for r in rows)/len(rows):.8f}"})

    sensitivity = []
    for fee in (0.0, 0.02):
        choices = defaultdict(list)
        for r in market_rows:
            p, y = r["model_yes_probability"], r["outcome"]
            yes_edge = p - r["transaction_yes_mark"] - fee
            no_edge = (1-p) - r["transaction_no_mark"] - fee
            if yes_edge >= no_edge:
                side, edge, price, win = "YES", yes_edge, r["transaction_yes_mark"], y
            else:
                side, edge, price, win = "NO", no_edge, r["transaction_no_mark"], 1-y
            if edge >= 0.05:
                choices[(r["city"], r["local_date"])].append((edge, r["contract"], side, price, win))
        picks = []
        for event, options in choices.items():
            edge, contract, side, price, win = max(options, key=lambda x: (x[0], x[1]))
            picks.append((event, edge, contract, side, price, win))
        picks.sort(key=lambda p: (p[0][1], p[0][0]))
        pnls = [win-price-fee for _, _, _, _, price, win in picks]
        cumulative = peak = drawdown = 0.0
        for pnl in pnls:
            cumulative += pnl
            peak = max(peak, cumulative)
            drawdown = max(drawdown, peak-cumulative)
        sensitivity.append({"model": "HRRR_12z_f07", "fee_per_contract": f"{fee:.2f}",
                            "threshold_edge": "0.05", "source": "paired_transaction_proxy_not_quote",
                            "candidate_city_days": len(picks), "candidate_contracts": len(picks),
                            "sum_expected_value": f"{sum(p[1] for p in picks):.6f}",
                            "realized_pnl_sensitivity": f"{sum(pnls):.6f}",
                            "max_drawdown_sensitivity": f"{drawdown:.6f}",
                            "executable_positions": 0})

    write_csv(out / "physical-metrics.csv", physical)
    write_csv(out / "test-predictions.csv", predictions)
    write_csv(out / "market-event-scores.csv", event_scores)
    write_csv(out / "market-metrics.csv", market_metrics)
    write_csv(out / "transaction-price-sensitivity.csv", sensitivity)
    print("HRRR physical " + ",".join(f"{r['variant']} MAE={r['mae_f']} CRPS={r['crps_f']} logloss={r['log_loss']}" for r in physical))
    for row in market_metrics:
        print("HRRR market " + ",".join(str(row[k]) for k in ("source", "city_days", "contracts", "event_mean_brier", "event_mean_log_loss")))
    for row in sensitivity:
        print("HRRR transaction sensitivity " + ",".join(str(row[k]) for k in ("fee_per_contract", "candidate_city_days", "sum_expected_value", "realized_pnl_sensitivity", "max_drawdown_sensitivity", "executable_positions")))


if __name__ == "__main__":
    main()
