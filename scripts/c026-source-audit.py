"""Independent offline verification of C026 source probe; no observation labels."""
import csv, datetime as dt, hashlib, io, json, math, pathlib, sys
p=pathlib.Path(sys.argv[1])
out=pathlib.Path("results/C026/f00-audit")
out.mkdir(parents=True,exist_ok=False)
ledger=json.loads((p/"requests.json").read_text())
assert len(ledger)==18 and len({r["label"] for r in ledger})==18
assert all(r["status"]==200 and "error" not in r for r in ledger)
assert sum(r["bytes"] for r in ledger)==157178
products={"noaa-hrrr-forecast-48-hour":("0.1.0","TZ0XF3MNF3ZW4NETP4J0",{"KSEA":(112,277),"KORD":(387,1163)}),"noaa-gfs-forecast":("0.2.7","6W2FZCEFX4QPSQCVKTT0",{"KSEA":(170,231),"KORD":(192,368)})}
dates=("2024-01-15","2024-07-15")
sites=("KSEA","KORD")
raws={}
work=[]
for r in ledger:
    raw=(p/(r["label"]+".response")).read_bytes()
    assert len(raw)==r["bytes"] and hashlib.sha256(raw).hexdigest()==r["sha256"]
    raws[r["label"]]=raw
    h={k.lower():v for k,v in r["headers"].items()}
    work.append([r["label"],r["bytes"],h.get("x-dynamical-work-units",""),r["sha256"]])
def write(name,header,rows):
    with (out/name).open("w") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def utc(s):
    x=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    return x.replace(tzinfo=dt.timezone.utc) if x.tzinfo is None else x.astimezone(dt.timezone.utc)
points=[]
for model,(version,snapshot,indices) in products.items():
    meta=json.loads(raws["metadata-"+model])
    assert meta["id"]==model and meta["version"]==version and meta["license"]=="CC-BY-4.0"
    for site in sites:
        for date in dates:
            label=f"{model}-{site}-{date}"
            result=json.loads(raws[label])["results"]
            assert len(result)==1
            r=result[0]
            assert r["dataProduct"]=={"id":model,"version":version} and r["snapshotId"]==snapshot
            assert r["variables"]["temperature_2m"]["unit"]=="degree_Celsius"
            g=r["point"]["selected"]["grid"]
            idx=(g["yIndex"],g["xIndex"]) if model.startswith("noaa-hrrr") else (g["latitudeIndex"],g["longitudeIndex"])
            assert idx==indices[site]
            assert len(r["forecasts"])==1
            f=r["forecasts"][0]
            init=utc(f["initTime"])
            assert init==utc(date+"T00:00:00Z")
            assert f["leadTimeHours"]==list(range(37)) and len(f["validTimes"])==len(f["data"]["temperature_2m"])==37
            for lead,valid,value in zip(f["leadTimeHours"],f["validTimes"],f["data"]["temperature_2m"]):
                assert utc(valid)==init+dt.timedelta(hours=lead) and math.isfinite(value)
                points.append([model,version,snapshot,site,init.isoformat(),lead,utc(valid).isoformat(),value,*idx])
assert len(points)==296
mos=[]
native=[]
for model in ("LAV","NBS"):
    for site in sites:
        for date in dates:
            label=f"iem-{model}-{site}-{date}"
            rows=list(csv.DictReader(io.StringIO(raws[label].decode("utf-8-sig"))))
            assert len(rows)==(190 if model=="LAV" else 92)
            seen=set();leads=set();runs=set();finite=0;missing=0
            start=utc(date)
            for r in rows:
                assert r["station"]==site and r["model"]==model
                init,valid=utc(r["runtime"]),utc(r["ftime"])
                assert start<=init<=start+dt.timedelta(days=1)
                lead=(valid-init).total_seconds()/3600
                assert lead.is_integer() and lead>0 and (init,valid) not in seen
                seen.add((init,valid));leads.add(int(lead));runs.add(init.hour)
                raw=r["tmp"].strip()
                value=None if raw in ("","M","-999","-9999") else float(raw)
                if value is not None:
                    assert math.isfinite(value) and -150<=value<=150
                    finite+=1
                else:missing+=1
                native.append([label,model,site,init.isoformat(),int(lead),valid.isoformat(),raw,"" if value is None else (value-32)*5/9])
            mos.append([label,model,site,date,len(rows),finite,missing,";".join(map(str,sorted(runs))),";".join(map(str,sorted(leads)))])
assert len(native)==1128
write("point-temperature.csv",["product","version","snapshot","station","init_utc","lead_hours","valid_utc","temperature_c","i","j"],points)
write("mos-temperature.csv",["request","model","station","init_utc","lead_hours","valid_utc","temperature_f_raw","temperature_c"],native)
write("mos-coverage.csv",["request","model","station","date","rows","finite","missing","run_hours","native_leads"],mos)
write("requests.csv",["label","body_bytes","work_units_header","sha256"],work)
(out/"gate.txt").write_text("requests=18\nbody_bytes=157178\npoint_values=296\nmos_records=1128\nfits=0\nstation_outcomes_opened=0\n")
print((out/"gate.txt").read_text())
print((out/"requests.csv").read_text())
print((out/"mos-coverage.csv").read_text())
