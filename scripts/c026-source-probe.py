"""C026 F00 tiny archive capability probe. No model fitting or station outcomes."""
import csv
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

OUT = pathlib.Path("results/C026/f00")
OUT.mkdir(parents=True, exist_ok=False)
MAX = 2 * 1024 * 1024
TOTAL = 36 * 1024 * 1024
DATES = ("2024-01-15", "2024-07-15")
SITES = {"KSEA": (47.44467, -122.31442), "KORD": (41.96017, -87.93164)}
MODELS = ("noaa-hrrr-forecast-48-hour", "noaa-gfs-forecast")
API = "https://api.dynamical.org"
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
ledger = []
checks = []
blocked = set()
received = 0
last = None

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

opener = urllib.request.build_opener(NoRedirect())

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def fetch(service, label, url, payload=None):
    global received, last
    if service in blocked:
        checks.append({"label": label, "status": "skipped_service_blocked"})
        return None
    if last is not None:
        time.sleep(max(0, 2 - (time.monotonic() - last)))
    if len(ledger) >= 18 or received >= TOTAL:
        raise RuntimeError("probe budget exhausted")
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    headers = {"User-Agent": "Aevral-C026-small-research-probe/1", "Accept": "application/json" if service == "dynamical" else "text/csv", "Accept-Encoding": "identity"}
    if body is not None:
        headers["Content-Type"] = "application/json"
        (OUT / (label + ".request.json")).write_bytes(body)
    record = {"service": service, "label": label, "url": url, "method": "GET" if body is None else "POST", "started_utc": now(), "status": None, "bytes": 0}
    raw = bytearray()
    try:
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            response = opener.open(req, timeout=60)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            record["status"] = response.status
            record["headers"] = dict(response.headers.items())
            ceiling = min(MAX, TOTAL - received)
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) > ceiling:
                raise ValueError("declared response exceeds cap")
            while len(raw) < ceiling:
                chunk = response.read(min(65536, ceiling - len(raw)))
                if not chunk:
                    break
                raw.extend(chunk)
            if len(raw) == ceiling and (declared is None or int(declared) != ceiling):
                raise ValueError("response reached cap; completeness not established")
            if declared is not None and int(declared) != len(raw):
                raise ValueError("incomplete response")
            if response.status != 200:
                raise ValueError("HTTP refusal or error")
    except Exception as exc:
        blocked.add(service)
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        last = time.monotonic()
        received += len(raw)
        record["finished_utc"] = now()
        record["bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        (OUT / (label + ".response")).write_bytes(raw)
        ledger.append(record)
        (OUT / "requests.json").write_text(json.dumps(ledger, indent=2) + "\n")
        print("request", label, record["status"], record["bytes"], record.get("error", ""), flush=True)
    return bytes(raw) if "error" not in record else None

def iso(s):
    x = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if x.utcoffset() != dt.timedelta(0):
        raise ValueError("not UTC")
    return x

def examine(label, fn, raw):
    if raw is None:
        if not any(c["label"] == label for c in checks):
            checks.append({"label": label, "status": "request_failed"})
        return
    try:
        checks.append({"label": label, "status": "parsed", **fn(raw)})
    except Exception as exc:
        checks.append({"label": label, "status": "schema_error", "error": f"{type(exc).__name__}: {exc}"})

def meta(raw, model):
    obj = json.loads(raw)
    assert obj["id"] == model and obj["type"] == "forecast"
    return {"product": obj["id"], "version": obj["version"], "capabilities": obj["capabilities"], "dimensions": obj.get("dimensions"), "license": obj.get("license")}

def forecast(raw, model, site, date):
    obj = json.loads(raw)
    assert len(obj["results"]) == 1
    r = obj["results"][0]
    assert r["dataProduct"]["id"] == model
    assert isinstance(r["snapshotId"], str) and r["snapshotId"]
    assert r["variables"]["temperature_2m"]["unit"] == "degree_Celsius"
    p = r["point"]
    assert p["method"] == "nearest"
    lat, lon = SITES[site]
    assert abs(p["requested"]["latitude"] - lat) < 1e-6 and abs(p["requested"]["longitude"] - lon) < 1e-6
    assert len(r["forecasts"]) == 1
    f = r["forecasts"][0]
    init = iso(f["initTime"])
    assert init == iso(date + "T00:00:00Z")
    leads = f["leadTimeHours"]
    vals = f["data"]["temperature_2m"]
    times = f["validTimes"]
    assert len(leads) == len(vals) == len(times)
    assert leads == list(range(37))
    assert all(iso(t) == init + dt.timedelta(hours=h) for t, h in zip(times, leads))
    assert all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)) for v in vals)
    selected = p["selected"]
    slat, slon = selected["latitude"], selected["longitude"]
    assert -90 <= slat <= 90 and -180 <= slon <= 180
    phi1, phi2 = math.radians(lat), math.radians(slat)
    a = math.sin((phi2-phi1)/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(math.radians(slon-lon)/2)**2
    distance_km = 6371*2*math.asin(min(1, math.sqrt(a)))
    assert distance_km <= (5 if model.startswith("noaa-hrrr") else 40)
    return {"product": r["dataProduct"], "site": site, "init": f["initTime"], "snapshot": r["snapshotId"], "selected": selected, "distance_km": distance_km, "leads": len(leads), "finite": sum(v is not None for v in vals), "canonical": f.get("links", {}).get("canonical")}

def mos(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    assert reader.fieldnames and len(reader.fieldnames) > 1
    rows = list(reader)
    assert rows and all(None not in r for r in rows)
    return {"columns": reader.fieldnames, "rows": len(rows), "first": rows[0], "last": rows[-1]}

for model in MODELS:
    label = "metadata-" + model
    examine(label, lambda raw: meta(raw, model), fetch("dynamical", label, API + "/v1/data-products/" + model))
for date in DATES:
    for model in MODELS:
        capability = next((x for x in checks if x["label"] == "metadata-" + model), {})
        for site, (lat, lon) in SITES.items():
            label = f"{model}-{site}-{date}"
            if "forecastTimeSeries" not in capability.get("capabilities", []):
                checks.append({"label": label, "status": "skipped_capability_unverified"})
                continue
            query = {"dataProductId": model, "location": {"latitude": lat, "longitude": lon}, "variables": ["temperature_2m"], "initTime": date + "T00:00:00Z", "maxLeadTimeHours": 36}
            examine(label, lambda raw: forecast(raw, model, site, date), fetch("dynamical", label, API + "/v1/forecasts", {"queries": [query]}))
for date in DATES:
    end = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
    for model in ("LAV", "NBS"):
        for site in SITES:
            label = f"iem-{model}-{site}-{date}"
            args = {"station": site, "model": model, "sts": date + "T00:00Z", "ets": end + "T00:00Z", "format": "csv"}
            examine(label, mos, fetch("iem", label, IEM + "?" + urllib.parse.urlencode(args)))
(OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
(OUT / "gate.txt").write_text(f"requests={len(ledger)}\nresponse_body_bytes={received}\nparsed_checks={sum(x['status']=='parsed' for x in checks)}\nblocked_services={','.join(sorted(blocked))}\nfits=0\nstation_outcomes_opened=0\n")
for x in checks:
    print("check", json.dumps(x, separators=(",", ":")), flush=True)
print((OUT / "gate.txt").read_text())
with (OUT / "EVIDENCE.sha256").open("w") as f:
    for p in sorted(OUT.iterdir()):
        if p.name != "EVIDENCE.sha256":
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
