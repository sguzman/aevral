"""Restore frozen C025 model archives by exact registry identity; no training."""
import csv, hashlib, os, pathlib, subprocess, sys, zipfile
site=sys.argv[1]
assert site in ("KSEA","KORD")
root=pathlib.Path("results/C025")
rows=list(csv.DictReader((root/"s03/development-artifacts.csv").open()))
for r in csv.DictReader((root/"s04/development-partial.csv").open()):
    r["name"]=f"c025-encoder-{r['station']}-{r['track']}"
    rows.append(r)
rows.extend(csv.DictReader((root/"s04/incumbent-development.csv").open()))
assert len(rows)==20 and len({r["artifact"] for r in rows})==20
base=pathlib.Path("frozen")
base.mkdir()
found=set()
for r in rows:
    parts=r["name"].split("-")
    if parts[1]=="encoder":
        _,family,station,track=parts
    else:
        _,_,station,family,track=parts
    if station!=site:continue
    recipe=(family,track)
    assert recipe not in found
    found.add(recipe)
    dest=base/f"{family}-{track}"
    dest.mkdir()
    z=dest/"archive.zip"
    with z.open("wb") as f:
        subprocess.run(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{r['artifact']}/zip"],stdout=f,check=True)
    assert z.stat().st_size==int(r["zip_bytes"])
    with z.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==r["sha256"]
    with zipfile.ZipFile(z) as f:
        assert set(f.namelist())=={"fit-success.txt","model.bin","scales.csv","predictions.csv","summary.csv","resources.txt","fit.log","EVIDENCE.sha256"}
        f.extractall(dest)
    subprocess.run(["sha256sum","-c","EVIDENCE.sha256"],cwd=dest,check=True)
    z.unlink()
    print("restored",site,family,track,r["artifact"],flush=True)
assert found=={(f,t) for f in ("ridge","mlp") for t in ("A","B","C")}|{("encoder",t) for t in ("flat","spatial","temporal")}|{("incumbent","A")}
