"""C029 P03: deterministic as-of feature construction from verified archive CSVs.
No target outcome, fitted parameters, or score inputs.
"""
import csv,sys,pathlib,json,hashlib,math,bisect,itertools
from collections import defaultdict,Counter
from statistics import fmean,pstdev
def read(p):
    with p.open(newline="") as f:yield from csv.DictReader(f)
def write(p,header,rows):
    with p.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def mi(s):
    assert len(s)>=7 and s[4]=="-"
    y,m=int(s[:4]),int(s[5:7]);assert 1<=m<=12
    return 12*y+m-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def verify(root,allowed=None):
    checked=set()
    for line in (root/"EVIDENCE.sha256").read_text().splitlines():
        h,n=line.split(maxsplit=1);n=n.strip().lstrip("*")
        assert pathlib.Path(n).name==n
        if allowed is not None and n not in allowed:continue
        assert sha(root/n)==h,(root,n);checked.add(n)
    if allowed is not None:assert checked==allowed
RATE={"RUC","LFPART","CUT","CUM","RATESAV"}
SIGNED={"RINVCHI","RNX","RENTI","NPSAV","TRANPF","NBRBASA","NBRECBASA","YNGSUB","YNDPAID","YNUCPRFW","YNOSG","YNSD"}
def mode(s):return "pp_difference" if s in RATE else "signed_difference" if s in SIGNED else "pct_growth"
def delta(s,vals,t,lag):
    a,b=vals.get(t),vals.get(t-lag)
    if a is None or b is None:return None
    if s=="M1" and (t-lag<mi("2020-05")<=t or (t>=mi("2019-01") and t-lag<=mi("2019-12"))):return None
    if s in RATE or s in SIGNED:return a-b
    return 100*(a/b-1) if a>0 and b>0 else None
def names(s):
    ns=[f"chg_lag{i}" for i in range(4)]
    if s!="POP":ns+=["chg_12m"]
    ns+=["mean3","sd3","reference_age_months","vintage_age_months"]
    if s in RATE:ns+=["rate_level"]
    return ns
def main():
    assert len(sys.argv)==4,"usage: cohort.csv roots-dir out-dir"
    cohort,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
    assert sha(cohort)=="338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111"
    c=list(read(cohort));assert len(c)==3118 and "actual_pp" not in c[0]
    keys={(r["target"],r["origin_utc"],r["horizon"],r["reference_month"]) for r in c};assert len(keys)==3118
    parts={}
    for r in c:
        o=mi(r["origin_et_month"]);assert parts.setdefault(o,r["partition"])==r["partition"]
    origins=sorted(parts);assert len(origins)==322 and origins==list(range(mi("2000-01"),mi("2026-10")+1))
    data={o:{} for o in origins};provenance=[];dictionary=[];source_stats=[];seen_series=set();total=0
    for label,expected,expected_cells in [("cpi",2,491790),("macro",12,2807429),("monthly",19,4150737),("quarterly",31,1409696),("diverse",8,419828),("recovery",24,359693)]:
        d=root/label;is_cpi=label=="cpi";verify(d,{"vintage-panel.csv","vintage-coverage.csv"} if is_cpi else None)
        if is_cpi:
            meta={s:{"group":"prices","frequency":"M","observation_frequency":"M","unit_context":"Seasonally adjusted CPI index; base period may vary across vintages"} for s in ["PCPI","PCPIX"]}
        else:
            a=json.loads((d/"audit.json").read_text());assert a["accepted"]==expected and a["nonmissing_cells"]==expected_cells
            meta={r["series"]:r for r in a["series"] if r["status"]=="accepted"}
        assert len(meta)==expected and not (seen_series&set(meta))
        coverage=defaultdict(dict)
        for r in read(d/"vintage-coverage.csv"):
            s=r["series"];assert s in meta
            if is_cpi:
                v=r["vintage_month"];av=mi(v)+1;vf="M"
            else:
                v=r["vintage_label"];av=mi(r["available_et_date"]);vf=r["frequency"]
            assert av not in coverage[s] and vf==meta[s]["frequency"]
            coverage[s][av]=(v,int(r["nonmissing_levels"]))
        assert set(coverage)==set(meta)
        got=set();count=0
        for s,records in itertools.groupby(read(d/("vintage-panel.csv" if is_cpi else "macro-vintage-panel.csv")),lambda r:r["series"]):
            assert s in meta and s not in got;got.add(s);seen_series.add(s)
            vf=meta[s]["frequency"];of=meta[s].get("observation_frequency","M");assert vf in ("M","Q") and of in ("M","Q")
            if label in ("quarterly","recovery"):assert of=="Q"
            if label=="diverse":assert of==("M" if s in {"TRBASA","NBRBASA","NBRECBASA","BASEBASA"} else "Q")
            step=1 if of=="M" else 3
            vals=defaultdict(dict);n=0
            for r in records:
                t=mi(r["reference_month"]);av=mi(r["conservative_available_et_date"])
                v=r["vintage_month"] if is_cpi else r["vintage_label"]
                assert av in coverage[s] and coverage[s][av][0]==v and t<av
                assert of!="Q" or t%12 in (2,5,8,11)
                if not is_cpi:assert r["vintage_frequency"]==vf and r.get("observation_frequency",of)==of
                assert t not in vals[av];value=float(r["index_level"] if is_cpi else r["level"]);assert math.isfinite(value)
                vals[av][t]=value;n+=1
            assert all(len(vals.get(av,{}))==nn for av,(_,nn) in coverage[s].items()),s
            count+=n
            avs=sorted(coverage[s]);ns=names(s);statuses=Counter()
            for field in ns:
                kind=mode(s) if field.startswith(("chg","mean","sd")) else ("rate_level_pp" if field=="rate_level" else "months")
                dictionary.append((f"{s}__{field}",s,meta[s]["group"],of,vf,kind,field,label,meta[s]["unit_context"]))
            for o in origins:
                ix=bisect.bisect_right(avs,o)-1;av=avs[ix] if ix>=0 else None
                v=coverage[s][av][0] if av is not None else "";vage=o-av if av is not None else None
                vv=vals.get(av,{});t=max(vv) if vv else None;age=o-t if t is not None else None
                if t is not None:assert t<o
                status="usable"
                if av is None:status="no_vintage"
                elif vage>(0 if vf=="M" else 2):status="stale_vintage"
                elif t is None:status="empty_vintage"
                elif age>(6 if of=="M" else 9):status="stale_reference"
                features={f:None for f in ns}
                if status=="usable":
                    span=12 if s=="POP" else step
                    changes=[delta(s,vv,t-i*step,span) for i in range(4)]
                    for i,z in enumerate(changes):features[f"chg_lag{i}"]=z
                    if s!="POP":features["chg_12m"]=delta(s,vv,t,12)
                    if all(z is not None for z in changes[:3]):
                        features["mean3"]=fmean(changes[:3]);features["sd3"]=pstdev(changes[:3])
                    features["reference_age_months"]=age;features["vintage_age_months"]=vage
                    if s in RATE:features["rate_level"]=vv[t]
                for f,z in features.items():
                    assert z is None or math.isfinite(z)
                    data[o][f"{s}__{f}"]=z
                statuses[status]+=1
                provenance.append((fmt(o),s,of,vf,v,fmt(av)+"-01" if av is not None else "",fmt(t) if t is not None else "",age,vage,status))
            source_stats.append((s,label,of,vf,n,len(avs),*(statuses[k] for k in ["usable","no_vintage","stale_vintage","empty_vintage","stale_reference"])))
            print(s,n,dict(statuses),flush=True)
        assert got==set(meta) and count==expected_cells,(label,count,expected_cells)
        total+=count
    assert len(seen_series)==96 and total==9639173 and len(provenance)==30912
    dictionary.sort();fields=[r[0] for r in dictionary];assert len(fields)==len(set(fields))==868
    assert all(set(data[o])==set(fields) for o in origins)
    write(out/"feature-dictionary.csv",["feature","series","group","observation_frequency","vintage_frequency","transform","field","source_registry","source_units"],dictionary)
    write(out/"origin-features.csv",["origin_et_month"]+fields,([fmt(o)]+[data[o][f] for f in fields] for o in origins))
    write(out/"source-origin-provenance.csv",["origin_et_month","series","observation_frequency","vintage_frequency","vintage_label","available_et_date","latest_reference_month","reference_age_months","vintage_age_months","status"],provenance)
    write(out/"source-summary.csv",["series","source_registry","observation_frequency","vintage_frequency","cells","vintages","usable","no_vintage","stale_vintage","empty_vintage","stale_reference"],sorted(source_stats))
    write(out/"cohort-feature-index.csv",list(c[0]),([r[k] for k in c[0]] for r in c))
    coverage_rows=[];dups=defaultdict(list)
    for f in fields:
        vector=tuple(data[o][f] for o in origins);dups[vector].append(f)
        for partition in ("train","development","gap","assessment","ALL"):
            os=[o for o in origins if partition=="ALL" or parts[o]==partition]
            n=sum(data[o][f] is not None for o in os)
            coverage_rows.append((f,partition,len(os),n,len(os)-n))
    write(out/"feature-coverage.csv",["feature","partition","origins","nonmissing","missing"],coverage_rows)
    dup_rows=[(i+1,f) for i,fs in enumerate(v for v in dups.values() if len(v)>1) for f in fs]
    write(out/"duplicate-feature-vectors.csv",["group","feature"],dup_rows)
    summary={"source_series":len(seen_series),"numeric_vintage_cells":total,"origins":len(origins),"cohort_keys":len(c),"candidate_columns":len(fields),"source_origin_rows":len(provenance),"nonmissing_feature_cells":sum(v is not None for row in data.values() for v in row.values()),"duplicate_vector_groups":sum(len(v)>1 for v in dups.values()),"all_missing_features":sum(all(x is None for x in v) for v in dups for _ in dups[v]),"outcomes_read":False,"model_fits":0}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS P03",json.dumps(summary,sort_keys=True))
if __name__=="__main__":main()
