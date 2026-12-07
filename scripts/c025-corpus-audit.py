"""Independent offline audit of all frozen C025 corpus artifacts."""
import csv, pathlib, hashlib, zipfile, math, subprocess, tempfile
import numpy as np
base=pathlib.Path("results/C025/s02")
out=base/"audit"
out.mkdir(parents=True,exist_ok=True)
manifest=list(csv.DictReader(pathlib.Path("campaigns/025-spatial-grid/S02-chunks.csv").open()))
artifacts=list(csv.DictReader((base/"artifacts.csv").open()))
assert len(manifest)==len(artifacts)==21
vars=["temperature_2m","dew_point_temperature_2m","pressure_reduced_to_mean_sea_level","wind_u_10m","wind_v_10m","total_cloud_cover_atmosphere"]
sites={"KSEA":(112,277),"KORD":(387,1163)}
rows=[]; resources=[]; hourly=[]
prev=54768
for m,a in zip(manifest,artifacts):
    chunk=int(m["time_chunk"])
    assert chunk==int(a["chunk"])
    lo,hi=int(m["index_start"]),int(m["index_end_exclusive"])
    n=hi-lo
    assert lo==prev and n==int(m["hours"]); prev=hi
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)
        z=p/"artifact.zip"
        with z.open("wb") as f:
            subprocess.run(["gh","api",f"repos/{__import__('os').environ['GITHUB_REPOSITORY']}/actions/artifacts/{a['artifact']}/zip"],stdout=f,check=True)
        assert z.stat().st_size==int(a["zip_bytes"])
        assert hashlib.file_digest(z.open("rb"),"sha256").hexdigest()==a["sha256"]
        with zipfile.ZipFile(z) as f:
            assert all("/" not in name and ".." not in name for name in f.namelist())
            f.extractall(p)
        subprocess.run(["sha256sum","-c","EVIDENCE.sha256"],cwd=p,check=True)
        summary=list(csv.DictReader((p/"summary.csv").open()))
        assert len(summary)==12
        seen=set()
        masks={site:np.ones((n,3),dtype=bool) for site in sites}
        for r in summary:
            var,site=r["variable"],r["station"]
            assert var in vars and site in sites and (var,site) not in seen
            seen.add((var,site))
            assert (int(r["iy"]),int(r["ix"]))==sites[site]
            assert (int(r["time_index_start"]),int(r["time_index_end_exclusive"]))==(lo,hi)
            assert (int(r["first_epoch"]),int(r["last_epoch_exclusive"]))==(int(m["epoch_start"]),int(m["epoch_end_exclusive"]))
            key=f"{var}-{site}-chunk-{chunk}"
            assert r["key"]==key
            raw=p/(key+".f32")
            assert raw.stat().st_size==int(r["decoded_bytes"])==n*625*4
            assert hashlib.file_digest(raw.open("rb"),"sha256").hexdigest()==r["sha256"]
            v=np.fromfile(raw,dtype="<f4").reshape(n,25,25)
            assert not np.isinf(v).any()
            finite=np.isfinite(v)
            center=finite[:,12,12]
            inner=finite[:,8:17,8:17]
            complete=finite.all(axis=(1,2))
            counts=[int(finite.sum()),int(center.sum()),int(inner.sum()),int(complete.sum())]
            assert counts==[int(r[k]) for k in ["finite","center_finite","inner9_finite","complete_patch_hours"]]
            masks[site][:,0]&=center
            masks[site][:,1]&=inner.all(axis=(1,2))
            masks[site][:,2]&=complete
            rows.append([chunk,var,site,n,*counts,float(v[finite].min()) if counts[0] else "",float(v[finite].max()) if counts[0] else "",r["sha256"]])
        assert seen=={(v,s) for v in vars for s in sites}
        for site,mask in masks.items():
            hourly.extend([site,lo+i,*map(int,m)] for i,m in enumerate(mask))
        ingress=(p/"ingress.txt").read_text().splitlines()
        accepted=int(next(l.split()[1] for l in ingress if len(l.split())>2 and l.split()[2]=="ACCEPT"))
        dropped=int(next(l.split()[1] for l in ingress if len(l.split())>2 and l.split()[2]=="DROP"))
        assert accepted<=int(m["ingress_quota_bytes"])
        assert "exit_status=0" in (p/"status.txt").read_text()
        rss=int(next(l.split(":")[-1] for l in (p/"resources.txt").read_text().splitlines() if "Maximum resident set size" in l))
        resources.append([chunk,accepted,dropped,rss,int(a["zip_bytes"])])
        print("verified",chunk,"ingress",accepted,flush=True)
assert prev==98640 and len(rows)==252 and len(hourly)==87744
total=sum(r[1] for r in resources)+165743579
assert total<=4294967296
def write(name,header,data):
    with (out/name).open("w") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
write("cubes.csv",["chunk","variable","station","hours","finite","center_finite","inner9_finite","complete_patch_hours","minimum","maximum","sha256"],rows)
write("resources.csv",["chunk","accepted_ip_bytes","dropped_ip_bytes","rss_kib","zip_bytes"],resources)
write("hourly-coverage.csv",["station","time_index","all_center","all_inner9","all_patch25"],hourly)
(out/"gate.txt").write_text(f"cubes={len(rows)}\nexpected_values={sum(r[3]*625 for r in rows)}\nfinite_values={sum(r[4] for r in rows)}\ncombined_ingress_bytes={total}\nfits=0\n")
