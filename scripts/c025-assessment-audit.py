"""Independent score and paired 7-day UTC block audit, no model fits."""
import csv, hashlib, pathlib, subprocess, os, zipfile, math, datetime, random, collections
root=pathlib.Path("results/C025/s04")
out=root/"assessment-audit";out.mkdir(exist_ok=True)
raw=pathlib.Path("assessment-extracted");raw.mkdir(exist_ok=True)
inventory=list(csv.DictReader((root/"assessment-artifacts.csv").open()))
assert len(inventory)==2 and {r["station"] for r in inventory}=={"KSEA","KORD"}
frozen=list(csv.DictReader((root/"incumbent-audit/fits.csv").open()))
assert len(frozen)==20
receipts={(r["station"],r["family"],r["track"]):r for r in frozen}
assert len(receipts)==20
logged={(r["station"],r["family"],r["track"]):r for r in csv.DictReader((root/"assessment-2025.csv").open())}
assert len(logged)==20
recipes=[(f,t) for f in ("ridge","mlp") for t in ("A","B","C")]+[("encoder",t) for t in ("flat","spatial","temporal")]+[("incumbent","A")]
keys=list(csv.DictReader(open("results/C025/s02/cohort/origins.csv")))
epoch=datetime.datetime(2000,1,1,tzinfo=datetime.timezone.utc)
expected={s:[int(r["origin_minutes_since_2000"]) for r in keys if r["station"]==s and r["partition"]=="2025"] for s in ("KSEA","KORD")}
scores=[]; leads=[]; months=[]; seasons=[]; pairs=[]; fits=[]
assert {s:len(k) for s,k in expected.items()}=={"KSEA":7998,"KORD":7712}
# Each origin has 24 equally weighted forecast leads.
errors={}
targets={}
def write(name,head,rows):
    with (out/name).open("w") as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
def stats(v):
    n=len(v)
    return [n,math.fsum(abs(e) for e in v)/n,math.sqrt(math.fsum(e*e for e in v)/n),math.fsum(v)/n]
for a in inventory:
    site=a["station"]
    assert a["run"]=="48150267258"
    path=raw/site;path.mkdir()
    z=path/"archive.zip"
    with z.open("wb") as f:
        subprocess.run(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{a['artifact']}/zip"],stdout=f,check=True)
    assert z.stat().st_size==int(a["zip_bytes"])
    with z.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==a["sha256"]
    with zipfile.ZipFile(z) as f:
        assert all("/" not in n and ".." not in n for n in f.namelist())
        f.extractall(path)
    subprocess.run(["sha256sum","-c","EVIDENCE.sha256"],cwd=path,check=True)
    summary_rows=list(csv.DictReader((path/"assessment.csv").open()))
    summaries={(r["family"],r["track"]):r for r in summary_rows}
    assert len(summary_rows)==10 and set(summaries)==set(recipes)
    assert set(p.name for p in path.glob("*.predictions.csv"))=={f"{f}-{t}.predictions.csv" for f,t in recipes}
    for family,track in recipes:
        name=f"{site}/{family}/{track}"
        summary=summaries[family,track]
        receipt=receipts[site,family,track]
        params=int(receipt["parameters"])
        train=int(receipt["train"])
        assert summary["record"]=="inference" and summary["station"]==site and summary["year"]=="2025"
        assert int(summary["origins"])==len(expected[site]) and int(summary["parameters"])==params
        for k in ("station","family","track","year","origins","parameters","mae","rmse","bias","max_replay_delta"):
            assert summary[k]==logged[site,family,track][k]
        err=[]; y=[]; month=collections.defaultdict(list); season=collections.defaultdict(list)
        with (path/f"{family}-{track}.predictions.csv").open() as f:
            rd=csv.DictReader(f)
            for i,r in enumerate(rd):
                origin=expected[site][i//24];lead=i%24+1
                assert (r["station"],r["family"],r["track"],int(r["origin"]),int(r["lead"]))==(site,family,track,origin,lead)
                t,p=float(r["target_c"]),float(r["prediction_c"])
                assert math.isfinite(t) and math.isfinite(p)
                y.append(t);err.append(p-t)
                m=(epoch+datetime.timedelta(minutes=origin+60)).month
                month[m].append(p-t)
                season[("DJF","MAM","JJA","SON")[(m%12)//3]].append(p-t)
        assert len(err)==len(expected[site])*24
        if site in targets:assert y==targets[site]
        else:targets[site]=y
        key=(site,family,track);assert key not in errors
        errors[key]=[math.fsum(abs(e) for e in err[i:i+24])/24 for i in range(0,len(err),24)]
        s=stats(err)
        for k,v in zip(("mae","rmse","bias"),s[1:]):assert abs(v-float(summary[k]))<1e-8
        scores.append([site,family,track,train,params,*s])
        for l in range(24):leads.append([site,family,track,l+1,*stats(err[l::24])])
        for m,v in sorted(month.items()):months.append([site,family,track,m,*stats(v)])
        for m,v in sorted(season.items()):seasons.append([site,family,track,m,*stats(v)])
        rss=int(next(l.split(":")[-1] for l in (path/f"{family}-{track}.resources.txt").read_text().splitlines() if "Maximum resident set size" in l))
        assert rss<=2097152
        fits.append([site,family,track,receipt["artifact"],a["artifact"],params,train,rss])
        # Preserve compact model/scale evidence digests, not large predictions.
        print("verified",name,*s,flush=True)
assert len(errors)==20
# Nonoverlapping seven-day UTC blocks anchored 2025-01-01 00:00.
# Resample complete blocks with replacement, including short final block,
# recompute origin-weighted differences. Equal-site statistic resamples same
# UTC blocks for both sites to preserve cross-city dependence.
start=int((datetime.datetime(2025,1,1,tzinfo=datetime.timezone.utc)-epoch).total_seconds()/60)
def blocks(site,left,right):
    b=collections.defaultdict(lambda:[0.,0])
    for o,a,c in zip(expected[site],errors[(site,*left)],errors[(site,*right)]):
        k=(o+60-start)//(7*1440)
        b[k][0]+=c-a;b[k][1]+=1
    return b
comparisons=[((f,a),(f,b)) for f in ("ridge","mlp") for a,b in (("A","B"),("B","C"),("A","C"))]
comparisons += [(("incumbent","A"),("ridge","C")), (("incumbent","A"),("encoder","temporal"))]
comparisons += [(("encoder",a),("encoder",b)) for a,b in (("flat","spatial"),("flat","temporal"),("spatial","temporal"))]
comparisons += [(("mlp",t),("encoder","temporal")) for t in ("A","B","C")]
for left,right in comparisons:
    bs={s:blocks(s,left,right) for s in expected}
    for group in ("KSEA","KORD","equal-city"):
        sites=list(expected) if group=="equal-city" else [group]
        keys=sorted(set().union(*(bs[s].keys() for s in sites)))
        def calc(sample):
            means=[]
            for s in sites:
                n=sum(bs[s].get(k,(0,0))[1] for k in sample)
                if n==0:return None
                means.append(math.fsum(bs[s].get(k,(0,0))[0] for k in sample)/n)
            return math.fsum(means)/len(means)
        point=calc(keys)
        rng=random.Random(42)
        reps=sorted(calc(rng.choices(keys,k=len(keys))) for _ in range(2000))
        assert len(reps)==2000
        pairs.append([group,*left,*right,len(keys),point,reps[49],reps[1949]])
write("scores.csv",["station","family","track","train","parameters","predictions","mae","rmse","bias"],scores)
write("leads.csv",["station","family","track","lead","predictions","mae","rmse","bias"],leads)
write("months.csv",["station","family","track","month","predictions","mae","rmse","bias"],months)
write("seasons.csv",["station","family","track","season","predictions","mae","rmse","bias"],seasons)
write("paired.csv",["station","left_family","left_track","right_family","right_track","blocks","delta_mae","ci_lower","ci_upper"],pairs)
write("fits.csv",["station","family","track","frozen_model_artifact","assessment_artifact","parameters","train","rss_kib"],fits)
(out/"gate.txt").write_text("successful_fits=20\nassessment_fits=0\nassessment_models=20\nassessment_predictions=3770400\npaired_replicates=2000\n")
