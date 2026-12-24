"""Account for elapsed C059 issue windows without generating forecasts."""
import json
import pathlib
import time

ROOT = pathlib.Path("results/C059/prospective")

def main():
    if (ROOT / "final.json").exists():
        print("C059 finalized; accounting unchanged")
        return
    meta = json.loads((ROOT / "meta.json").read_text())
    path = ROOT / "ledger.json"
    ledger = json.loads(path.read_text())
    now = int(time.time())
    added = 0
    for i in range(meta["slots"]):
        target = meta["start"] + i * meta["step"]
        key = str(target)
        # Minute 20 of the preceding hour is still eligible.
        deadline = target - 3600 + 21 * 60
        if now >= deadline and key not in ledger["forecasts"] and key not in ledger["failures"]:
            ledger["failures"][key] = "missed_deadline_no_forecast_recorded"
            added += 1
    if added:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    print("C059 accounting: forecasts=%d outcomes=%d failures=%d newly_missed=%d" %
          (len(ledger["forecasts"]), len(ledger["outcomes"]), len(ledger["failures"]), added))

if __name__ == "__main__":
    main()
