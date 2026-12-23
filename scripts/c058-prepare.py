"""Prepare ephemeral C058 paper inputs after frozen forecast replay."""
import csv,importlib.util,math,pathlib,sys
spec=importlib.util.spec_from_file_location("refs",pathlib.Path(__file__).with_name("c056-replay.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def main():
 natural,a,b,model,out=map(pathlib.Path,sys.argv[1:])
 assert m.sha(natural)=="3d794397ec5692bbdfd75a26dd79cf69bc38c592270f7cd9ebeb07c02bb13f5f"
 refs=m.prior_refs(a,b);selected={}
 with (model/"forecasts.csv").open(newline="") as f:
  r=csv.DictReader(f)
  for x in r:
   if (x["symbol"],x["horizon_hours"],x["target"])==("ETHUSDT","6","rv"):
    selected[int(x["origin_epoch"])]=max(math.exp(float(x["base3"])),1e-12)
 rows={s:{} for s in ("BTCUSDT","ETHUSDT")}
 with natural.open(newline="") as f:
  for x in csv.DictReader(f):
   if x["partition"]!="development" or x["horizon_hours"]!="6":continue
   s=x["symbol"];o=int(x["origin_epoch"])
   if o%21600 or o+21600>1735689600:continue
   prior=refs[s,6,"rv",o];sel=selected[o] if s=="ETHUSDT" else prior
   rows[s][o]=(float(x["future_return"]),float(x["past_rv_6"]),prior,sel)
 keys=sorted(set(rows["BTCUSDT"])&set(rows["ETHUSDT"]));assert keys
 with out.open("w",newline="") as f:
  w=csv.writer(f,lineterminator="\n");w.writerow(["symbol","origin_epoch","log_return","trailing","prior","selected"])
  for s in rows:
   for o in keys:w.writerow([s,o,*rows[s][o]])
 print(f"PASS_C058_PREPARE {len(keys)} zero assessment")
if __name__=="__main__":main()
