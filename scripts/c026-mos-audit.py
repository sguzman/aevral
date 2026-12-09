"""Independent offline audit of all frozen C026 station months."""
import csv, collections, datetime as dt, hashlib, json, math, pathlib, urllib.parse
root=pathlib.Path("results/C026")
def rows(p):
    with p.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def utc(s):
    t=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)
schedule=rows(pathlib.Path("campaigns/026-noaa-forecast/F02-mos-months.csv"))
assert len(schedule)==67 and len({r["start"] for r in schedule})==67
assert all(a["end"]==b["start"] for a,b in zip(schedule,schedule[1:]))
assert schedule[0]["start"]=="2021-04-01" and schedule[-1]["end"]=="2026-11-01"
report=[]; leads=collections.Counter(); accepted=0
for shard in ["pilot"]+[str(i) for i in range(33)]:
    p=root/"f01-mos" if shard=="pilot" else root/"f02-mos"/f"shard-{int(shard):02d}"
    expected={f"{m}-{s}-{r['start']}":(m,s,r["start"],r["end"]) for r in schedule if r["shard"]==shard for m in ("LAV","NBS") for s in ("KSEA","KORD")}
    cov=rows(p/"coverage.csv"); req=json.loads((p/"requests.json").read_text())
    assert len(cov)==len(req)==len(expected)
    assert {r["label"] for r in cov}=={r["label"] for r in req}==set(expected)
    assert {f.name for f in p.glob("*.normalized.csv")}=={x+".normalized.csv" for x in expected}
    ingress=""
    if shard not in ("pilot","0"):
        counts=[int(l.split()[1]) for l in (p/"ingress.txt").read_text().splitlines() if len(l.split())>2 and l.split()[2] in ("ACCEPT","DROP")]
        assert len(counts)==2 and 0<counts[0]<=20971520 and counts[1]==0
        assert "exit_status=0" in (p/"status.txt").read_text().splitlines()
        accepted+=counts[0]; ingress=counts[0]
    shard_body=0
    for c in cov:
        label=c["label"]; model,site,start,end=expected[label]
        raw=p/(label+".csv"); payload=raw.read_bytes()
        r=next(x for x in req if x["label"]==label)
        url="https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?"+urllib.parse.urlencode({"station":site,"model":model,"sts":start+"T00:00Z","ets":end+"T00:00Z","format":"csv"})
        assert r["url"]==url and r["status"]==200 and not r["error"]
        assert 0<len(payload)<2097152 and len(payload)==r["bytes"]==int(c["bytes"])
        assert hashlib.sha256(payload).hexdigest()==r["sha256"]
        shard_body+=len(payload)
        groups=collections.defaultdict(list); boundary=invalid=0
        for x in rows(raw):
            assert (x["model"],x["station"])==(model,site)
            i,v=utc(x["runtime"]),utc(x["ftime"])
            assert utc(start)<=i<=utc(end)
            if i==utc(end): boundary+=1; continue
            seconds=(v-i).total_seconds()
            if seconds<=0 or seconds%3600: invalid+=1; continue
            token=x["tmp"].strip()
            f=None if token in ("","M","-999","-9999") else float(token)
            assert f is None or math.isfinite(f) and -150<=f<=150
            groups[i,v].append((token,f))
        duplicates=sum(len(g)-1 for g in groups.values())
        conflicts=sum(len({f for _,f in g})>1 for g in groups.values())
        eligible={k:(min(t for t,_ in g),g[0][1]) for k,g in groups.items() if len({f for _,f in g})==1}
        missing=0; days=collections.defaultdict(set); n=0
        for x in rows(p/(label+".normalized.csv")):
            assert (x["model"],x["station"])==(model,site)
            i,v=utc(x["init_utc"]),utc(x["valid_utc"])
            lead=int(x["lead_hours"]); assert lead>0 and v-i==dt.timedelta(hours=lead)
            token,f=eligible.pop((i,v))
            assert x["temperature_f_raw"]==token
            if f is None:
                assert x["temperature_c"]==""; missing+=1
            else:
                assert math.isclose(float(x["temperature_c"]),(f-32)*5/9,rel_tol=0,abs_tol=1e-12)
            leads[model,site,start,lead,"missing" if f is None else "finite"]+=1
            days[i.date().isoformat()].add(i.hour); n+=1
        assert not eligible and n>0
        actual=dict(rows=n,missing=missing,end_boundary_rows=boundary,days=len(days),min_cycles_per_day=min(map(len,days.values())),max_cycles_per_day=max(map(len,days.values())),duplicate_extra_rows=duplicates,conflicting_keys_excluded=conflicts,invalid_lead_rows_excluded=invalid)
        assert all(int(c.get(k,0))==v for k,v in actual.items())
        assert json.loads(c["daily_init_hours"])=={k:sorted(v) for k,v in days.items()}
        report.append([shard,label,len(payload),n,missing,boundary,duplicates,conflicts,invalid,len(days)])
    assert shard_body<=16777216
    gate=dict(line.split("=",1) for line in (p/"gate.txt").read_text().splitlines())
    assert int(gate["requests"])==len(expected) and int(gate["body_bytes"])==shard_body and gate["fits"]==gate["station_outcomes_opened"]=="0"
    if ingress!="": assert ingress>=shard_body
assert len(report)==268
def write(name,header,data):
    with (root/name).open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
write("f02-mos-audit.csv",["shard","label","body_bytes","rows","missing","boundary","duplicates","conflicts","invalid","days"],report)
write("f02-mos-leads.csv",["model","station","month","lead_hours","status","count"],[list(k)+[v] for k,v in sorted(leads.items())])
assert accepted+1929551474+67108864<=4*1024**3
(root/"f02-mos-audit-summary.json").write_text(json.dumps({"months":67,"monthly_requests":268,"normalized_rows":sum(r[3] for r in report),"missing":sum(r[4] for r in report),"duplicates":sum(r[6] for r in report),"conflicts":sum(r[7] for r in report),"invalid":sum(r[8] for r in report),"new_accepted_ip_bytes":accepted,"cumulative_metered_ip_bytes":accepted+1929551474,"earlier_unmetered_body_bytes":3948770,"fits":0},indent=2)+"\n")
print((root/"f02-mos-audit-summary.json").read_text())
