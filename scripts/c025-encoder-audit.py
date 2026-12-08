"""Independent score and paired 7-day UTC block audit, no model fits."""
import csv, hashlib, pathlib, subprocess, os, zipfile, math, datetime, random, collections
root=pathlib.Path("results/C025/s04")
out=root/"development-audit";out.mkdir(exist_ok=True)
raw=pathlib.Path("dev-extracted");raw.mkdir(exist_ok=True)
inventory=list(csv.DictReader(open("results/C025/s03/development-artifacts.csv")))
new=list(csv.DictReader((root/"development-partial.csv").open()))
assert len(inventory)==12 and len(new)==6
for a in new:
    a["name"]=f"c025-encoder-{a['station']}-{a['track']}"
    inventory.append(a)
assert len({a["name"] for a in inventory})==18
keys=list(csv.DictReader(open("results/C025/s02/cohort/origins.csv")))
epoch=datetime.datetime(2000,1,1,tzinfo=datetime.timezone.utc)
expected={s:[int(r["origin_minutes_since_2000"]) for r in keys if r["station"]==s and r["partition"]=="2024"] for s in ("KSEA","KORD")}
scores=[]; leads=[]; months=[]; pairs=[]; fits=[]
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
    name=a["name"]
    if name.startswith("c025-encoder-"):
        _,family,site,track=name.split("-")
        assert track in ("flat","spatial","temporal")
    else:
        _,_,site,family,track=name.split("-")
        assert family in ("ridge","mlp") and track in ("A","B","C")
    assert site in expected
    path=raw/name;path.mkdir()
    z=path/"archive.zip"
    with z.open("wb") as f:
        subprocess.run(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{a['artifact']}/zip"],stdout=f,check=True)
    assert z.stat().st_size==int(a["zip_bytes"])
    with z.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==a["sha256"]
    with zipfile.ZipFile(z) as f:
        assert all("/" not in n and ".." not in n for n in f.namelist())
        f.extractall(path)
    subprocess.run(["sha256sum","-c","EVIDENCE.sha256"],cwd=path,check=True)
    summary=next(csv.DictReader((path/"summary.csv").open()))
    if family=="encoder":
        params={"flat":6747,"spatial":6646,"temporal":6655}[track]
    else:
        d={"A":80,"B":122,"C":222}[track]
        params=(d+1)*24 if family=="ridge" else {"A":6744,"B":6786,"C":6693}[track]
    train={"KSEA":23139,"KORD":24496}[site]
    assert (summary["station"],summary["family"],summary["track"])==(site,family,track)
    assert (int(summary["train"]),int(summary["origins"]),int(summary["parameters"]))==(train,len(expected[site]),params)
    assert (path/"fit-success.txt").read_text().strip()==f"{site},{family},{track},{params},{train}"
    assert sum(l.startswith("fit_success,") for l in (path/"fit.log").read_text().splitlines())==1
    err=[]; y=[]; month=collections.defaultdict(list)
    with (path/"predictions.csv").open() as f:
        rd=csv.DictReader(f)
        for i,r in enumerate(rd):
            origin=expected[site][i//24];lead=i%24+1
            assert (r["station"],r["family"],r["track"],int(r["origin"]),int(r["lead"]))==(site,family,track,origin,lead)
            t,p=float(r["target_c"]),float(r["prediction_c"])
            assert math.isfinite(t) and math.isfinite(p)
            y.append(t);err.append(p-t)
            month[(epoch+datetime.timedelta(minutes=origin+60)).month].append(p-t)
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
    rss=int(next(l.split(":")[-1] for l in (path/"resources.txt").read_text().splitlines() if "Maximum resident set size" in l))
    assert rss<=2097152
    fits.append([site,family,track,a["artifact"],params,train,rss])
    # Preserve compact model/scale evidence digests, not large predictions.
    print("verified",name,*s,flush=True)
assert len(errors)==18
# Nonoverlapping seven-day UTC blocks anchored 2024-01-01 00:00.
# Resample complete blocks with replacement, including short final block,
# recompute origin-weighted differences. Equal-site statistic resamples same
# UTC blocks for both sites to preserve cross-city dependence.
start=int((datetime.datetime(2024,1,1,tzinfo=datetime.timezone.utc)-epoch).total_seconds()/60)
def blocks(site,left,right):
    b=collections.defaultdict(lambda:[0.,0])
    for o,a,c in zip(expected[site],errors[(site,*left)],errors[(site,*right)]):
        k=(o+60-start)//(7*1440)
        b[k][0]+=c-a;b[k][1]+=1
    return b
comparisons=[]
for candidate in ("flat","spatial","temporal"):
    for control in (("mlp","A"),("mlp","B"),("mlp","C"),("ridge","C")):
        comparisons.append((control,("encoder",candidate)))
comparisons += [(("encoder","flat"),("encoder","spatial")),
                (("encoder","flat"),("encoder","temporal")),
                (("encoder","spatial"),("encoder","temporal"))]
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
write("paired.csv",["station","left_family","left_track","right_family","right_track","blocks","delta_mae","ci_lower","ci_upper"],pairs)
write("fits.csv",["station","family","track","artifact","parameters","train","rss_kib"],fits)
(out/"gate.txt").write_text("successful_fits=18\nnew_encoder_fits=6\nassessment_fits=0\npaired_replicates=2000\n")
