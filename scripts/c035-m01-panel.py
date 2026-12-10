"""Join verified C035 features to immutable C029 origin panel; no labels."""
import csv,hashlib,json,math,pathlib,sys
from collections import Counter
base=pathlib.Path(sys.argv[1]);src=pathlib.Path(sys.argv[2]);out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
 with p.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def verify(root):
 for line in (root/"EVIDENCE.sha256").read_text().splitlines():
  h,n=line.split();assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,(root,n)
verify(base);verify(pathlib.Path("results/C035/m00"));verify(pathlib.Path("results/C035/m01-a"))
a=json.loads(pathlib.Path("results/C035/m01-a/receipts.json").read_text())
assert all(next(r for r in a["sources"] if r["id"]==s)["status"]=="independent_audit_passed" for s in ("PPPI","PPPIX"))
panel=read(base/"origin-features.csv");dictionary=read(base/"feature-dictionary.csv");provenance=read(base/"source-origin-provenance.csv");cohort=read(base/"cohort-feature-index.csv")
assert len(panel)==322 and len(dictionary)==868 and len(provenance)==30912 and len(cohort)==3118
origins=[r["origin_et_month"] for r in panel];assert len(set(origins))==322 and set(origins)=={r["origin_et_month"] for r in cohort}
original_fields=list(panel[0]);newfields=[];new_source_rows=[];details={}
for s in ("PPPI","PPPIX","CF","CF3","DIFF","PI","EUH","CH","SOI"):
 ppi=s in ("PPPI","PPPIX")
 path=(pathlib.Path("results/C035/m00") if ppi else src)/(s+"-candidate-features.csv")
 if not path.exists():continue
 records=read(path);assert [r["origin"] for r in records]==origins and all(r["series"]==s for r in records)
 prefix=s if ppi else "CFNAI_"+s
 fields=["lag0","lag1","lag2","lag3","yoy" if ppi else "change1"]
 keys=[prefix+"__"+f for f in fields];assert not (set(keys)&set(original_fields+newfields));newfields+=keys
 for r,old in zip(records,panel):
  assert old["origin_et_month"]==r["origin"]
  available=(r["origin"]+"-01" if r["vintage"] else "") if ppi else r["release_date"]
  ref=r["latest_reference"] if ppi else r["data_month"]
  if r["status"]=="usable":
   assert ref<r["origin"] and available and available<=r["origin"]+"-01"
   if not ppi:assert available<r["origin"]+"-01" and r["as_of_date"]<=available
  else:assert all(not r[f] for f in fields)
  for f,k in zip(fields,keys):
   v=r[f];assert not v or math.isfinite(float(v));old[k]=v
  new_source_rows.append(dict(origin_et_month=r["origin"],series=prefix,observation_frequency="M",vintage_frequency="M",vintage_label=r["vintage"] if ppi else r["data_month"],available_et_date=available,latest_reference_month=ref,reference_age_months=r["age_months"],vintage_age_months="" if not available else "0" if ppi else str((int(r["origin"][:4])-int(available[:4]))*12+int(r["origin"][5:7])-int(available[5:7])),status=r["status"]))
 for f,k in zip(fields,keys):
  dictionary.append(dict(feature=k,series=prefix,group="prices" if ppi else "activity",observation_frequency="M",vintage_frequency="M",transform="same_vintage_pct_change" if ppi else "same_vintage_signed_difference" if f=="change1" else "signed_index_level",field=f,source_registry="C035/m00" if ppi else "C035/m01-b",source_units="percent" if ppi else "published index units"))
 details[prefix]={"finite":sum(bool(r[f]) for r in records for f in fields),"status":dict(Counter(r["status"] for r in records))}
 assert details[prefix]["finite"]>0
assert len(newfields)==5*len(details) and len(details)>=2
write(out/"origin-features.csv",original_fields+newfields,panel)
write(out/"feature-dictionary.csv",list(dictionary[0]),dictionary)
write(out/"source-origin-provenance.csv",list(provenance[0]),provenance+new_source_rows)
(out/"cohort-feature-index.csv").write_bytes((base/"cohort-feature-index.csv").read_bytes())
# Independent key-indexed relational comparison of all serialized original fields, and every appended source value.
restored={r["origin_et_month"]:r for r in read(out/"origin-features.csv")}
for r in read(base/"origin-features.csv"):
 assert all(restored[r["origin_et_month"]][f]==v for f,v in r.items())
for prefix in details:
 ppi=prefix in ("PPPI","PPPIX");s=prefix if ppi else prefix.removeprefix("CFNAI_")
 path=(pathlib.Path("results/C035/m00") if ppi else src)/(s+"-candidate-features.csv")
 for r in read(path):
  assert all(restored[r["origin"]][prefix+"__"+f]==r[f] for f in ("lag0","lag1","lag2","lag3","yoy" if ppi else "change1"))
parts={}
for r in cohort:
 o=r["origin_et_month"];assert parts.setdefault(o,r["partition"])==r["partition"]
fields=original_fields[1:]+newfields;coverage=[]
for f in fields:
 for part in ("train","development","gap","assessment","ALL"):
  q=[r for r in panel if part=="ALL" or parts[r["origin_et_month"]]==part];n=sum(bool(r[f]) for r in q)
  coverage.append(dict(feature=f,partition=part,origins=len(q),nonmissing=n,missing=len(q)-n))
write(out/"feature-coverage.csv",list(coverage[0]),coverage)
summary=dict(base_source_series=96,new_source_series=len(details),source_series=96+len(details),base_features=868,new_features=len(newfields),candidate_columns=len(fields),origins=322,cohort_keys=3118,source_origin_rows=len(provenance)+len(new_source_rows),new_nonmissing=sum(x["finite"] for x in details.values()),nonmissing_feature_cells=sum(bool(r[f]) for r in panel for f in fields),original_feature_positions_verified=322*868,outcomes_read=False,model_fits=0,sources=details)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("PASS expanded panel",json.dumps(summary,sort_keys=True))
