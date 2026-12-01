#!/usr/bin/env python3
"""Bounded unauthenticated discovery; persist metadata/aggregates only."""
import csv, datetime as dt, hashlib, json, sys, time
from collections import Counter
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode
raise SystemExit("Market API discovery suspended: see source-permission-gate.md")
BASE="https://external-api.kalshi.com/trade-api/v2"
SERIES="KXTXERCOTPEAKD"
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
sources=[];summary=[];roster={}
def get(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url,headers={"User-Agent":"Aevral-public-research/1.0","Accept":"application/json,text/html,*/*"}),timeout=30) as r:
                status=r.status;body=r.read(20_000_001);ctype=r.headers.get("Content-Type","")
        except HTTPError as e:
            status=e.code;body=e.read(100000);ctype=e.headers.get("Content-Type","")
        except (URLError,TimeoutError) as e:
            status=0;body=str(e).encode();ctype=""
        if status not in (0,429,500,502,503,504) or attempt==2:break
        time.sleep(2**attempt)
    assert len(body)<=20_000_000,"response too large"
    sources.append(dict(url=url,status=status,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),content_type=ctype,retrieved_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    if status!=200:return None
    return body
def api(path,params=None):
    b=get(BASE+path+("?"+urlencode(params) if params else ""))
    if b is None:return None
    try:return json.loads(b)
    except ValueError:return None
def write(name,fields,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
series=api("/series/"+SERIES)
cutoff=api("/historical/cutoff")
info=(series or {}).get("series",{})
if info:assert info["ticker"]==SERIES
metadata={k:info.get(k) for k in ("ticker","frequency","contract_url","contract_terms_url","settlement_sources","fee_type","fee_multiplier")}
metadata["historical_cutoff"]=cutoff
(out/"series-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
for path in ("/markets","/historical/markets"):
    cursor="";seen=set();n=0;reason="page_cap";counts=Counter();events=set();dates=[]
    for i in range(60):
        params={"series_ticker":SERIES,"limit":1000}
        if cursor:params["cursor"]=cursor
        data=api(path,params)
        if data is None:reason="unavailable";break
        markets=data.get("markets")
        if not isinstance(markets,list):reason="schema_mismatch";break
        for r in markets:
            ticker=r["ticker"]
            assert ticker.startswith(SERIES+"-"),"unexpected series"
            assert ticker not in seen,"duplicate within tier"
            seen.add(ticker);n+=1
            event=r["event_ticker"];events.add(event)
            counts[(str(r.get("status","")),str(r.get("result","")),str(r.get("strike_type","")))]+=1
            if r.get("close_time"):dates.append(r["close_time"])
            identity=(event,r.get("floor_strike"),r.get("cap_strike"),r.get("strike_type"))
            if ticker in roster:assert roster[ticker]==identity,"cross-tier identity conflict"
            roster[ticker]=identity
        nxt=data.get("cursor") or ""
        if not nxt:reason="complete";break
        assert nxt!=cursor,"cursor did not advance"
        cursor=nxt;time.sleep(.3)
    summary.append(dict(endpoint=path,markets=n,events=len(events),first_close=min(dates,default=""),last_close=max(dates,default=""),termination=reason,status_counts=json.dumps([dict(status=k[0],result=k[1],strike_type=k[2],count=v) for k,v in sorted(counts.items())])))
for url in ("https://www.ercot.com/gridinfo/load","https://www.ercot.com/gridinfo/load/load_hist","https://www.ercot.com/content/cdr/html/20261129_actual_loads_of_forecast_zones.html"):
    get(url)
write("sources.csv",["url","status","bytes","sha256","content_type","retrieved_utc"],sources)
write("coverage.csv",["endpoint","markets","events","first_close","last_close","termination","status_counts"],summary)
print("Distinct market identities",len(roster),"; no settlement or model verification. Terminations:",[(r["endpoint"],r["termination"]) for r in summary])
