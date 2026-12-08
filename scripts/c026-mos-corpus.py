"""Frozen dense station forecast corpus shard; no observation outcomes."""
import csv,datetime as dt,hashlib,io,json,math,os,pathlib,time,urllib.request,urllib.parse
shard=int(os.environ["SHARD"])
schedule=list(csv.DictReader(open("campaigns/026-noaa-forecast/F02-mos-months.csv")))
assert len(schedule)==67
months=[(r["start"],r["end"]) for r in schedule if r["shard"]==str(shard)]
assert 1<=len(months)<=2
out=pathlib.Path("results/C026/f02-mos")/f"shard-{shard:02d}"
out.mkdir(parents=True,exist_ok=True)
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
opener=urllib.request.build_opener(NoRedirect())
ledger=[];coverage=[];total=0;limit=2*1024*1024
def utc(s):
    x=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    return x.replace(tzinfo=dt.timezone.utc) if x.tzinfo is None else x.astimezone(dt.timezone.utc)
def write(name,header,rows):
    with (out/name).open("w") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
for start,end in months:
    for model in ("LAV","NBS"):
        for site in ("KSEA","KORD"):
            label=f"{model}-{site}-{start}"
            q=urllib.parse.urlencode({"station":site,"model":model,"sts":start+"T00:00Z","ets":end+"T00:00Z","format":"csv"})
            url="https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?"+q
            replay=os.environ.get("OFFLINE_REPLAY")
            if replay:
                assert shard==0
                source=pathlib.Path(replay)
                source_ledger=json.loads((source/"requests.json").read_text())
                rec=next(r for r in source_ledger if r["label"]==label)
                raw=(source/(label+".csv")).read_bytes()
                assert rec["url"]==url and rec["status"]==200 and not rec["error"]
                assert len(raw)==rec["bytes"] and hashlib.sha256(raw).hexdigest()==rec["sha256"]
                total+=len(raw)
                (out/(label+".csv")).write_bytes(raw)
                ledger.append(rec)
                (out/"requests.json").write_text(json.dumps(ledger,indent=2)+"\n")
            else:
                raw=bytearray();status=None;error=""
                try:
                    with opener.open(urllib.request.Request(url,headers={"User-Agent":"Aevral-C026-bounded-station-corpus/1","Accept-Encoding":"identity"}),timeout=60) as r:
                        status=r.status
                        assert status==200
                        while len(raw)<limit:
                            b=r.read(min(65536,limit-len(raw)))
                            if not b:break
                            raw.extend(b)
                        if len(raw)>=limit:raise ValueError("body cap reached")
                        if r.headers.get("Content-Length") is not None:assert int(r.headers["Content-Length"])==len(raw)
                except Exception as e:
                    error=f"{type(e).__name__}: {e}"
                finally:
                    total+=len(raw)
                    (out/(label+".csv")).write_bytes(raw)
                    ledger.append({"label":label,"url":url,"status":status,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"error":error})
                    (out/"requests.json").write_text(json.dumps(ledger,indent=2)+"\n")
                if error:raise RuntimeError(error)
            assert total<=16*1024*1024
            native=[];runs={};boundary=0;missing=0;duplicates=0;conflicts=0;invalid=0
            groups={}
            for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                assert r["station"]==site and r["model"]==model
                init,valid=utc(r["runtime"]),utc(r["ftime"])
                assert utc(start)<=init<=utc(end)
                if init==utc(end):
                    boundary+=1;continue
                lead=(valid-init).total_seconds()/3600
                if not lead.is_integer() or lead<=0:
                    invalid+=1;continue
                v=r["tmp"].strip()
                f=None if v in ("","M","-999","-9999") else float(v)
                if f is not None:assert math.isfinite(f) and -150<=f<=150
                groups.setdefault((init,valid),[]).append((v,f))
            for (init,valid),values in sorted(groups.items()):
                duplicates+=len(values)-1
                temps={f for _,f in values}
                if len(temps)>1:
                    conflicts+=1;continue
                f=next(iter(temps))
                v=sorted(v for v,_ in values)[0]
                if f is None:missing+=1
                lead=int((valid-init).total_seconds()/3600)
                native.append([model,site,init.isoformat(),lead,valid.isoformat(),v,"" if f is None else (f-32)*5/9])
                runs.setdefault(init.date().isoformat(),set()).add(init.hour)
            assert native
            write(label+".normalized.csv",["model","station","init_utc","lead_hours","valid_utc","temperature_f_raw","temperature_c"],native)
            coverage.append([label,len(raw),len(native),missing,boundary,len(runs),min(len(v) for v in runs.values()),max(len(v) for v in runs.values()),json.dumps({k:sorted(v) for k,v in sorted(runs.items())},separators=(",",":")),duplicates,conflicts,invalid])
            write("coverage.csv",["label","bytes","rows","missing","end_boundary_rows","days","min_cycles_per_day","max_cycles_per_day","daily_init_hours","duplicate_extra_rows","conflicting_keys_excluded","invalid_lead_rows_excluded"],coverage)
            print("monthly",*coverage[-1][:-1],sep=",",flush=True)
            if not replay:time.sleep(2)
assert len(coverage)==4*len(months)
print(f"mos_corpus_gate,{shard},{len(coverage)},{total},{sum(r[2] for r in coverage)},{sum(r[3] for r in coverage)}",flush=True)
(out/"gate.txt").write_text(f"requests={len(coverage)}\nbody_bytes={total}\nfits=0\nstation_outcomes_opened=0\n")
with (out/"EVIDENCE.sha256").open("w") as f:
    for p in sorted(out.iterdir()):
        if p.name not in ("EVIDENCE.sha256","pilot.log","resources.txt","ingress.txt","status.txt"):f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
