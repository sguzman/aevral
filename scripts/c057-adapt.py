"""Convert frozen C057 transformed forecasts and prior streams to scoring input."""
import csv,importlib.util,math,pathlib,sys
spec=importlib.util.spec_from_file_location("refs",pathlib.Path(__file__).with_name("c056-replay.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def main():
 a,b,model,out=map(pathlib.Path,sys.argv[1:])
 refs=m.prior_refs(a,b)
 recipes=("prior_reference","base1","base2","base3","equal","stack")
 with (model/"forecasts.csv").open(newline="") as src,out.open("w",newline="") as dst:
  r=csv.reader(src);assert next(r)==["symbol","horizon_hours","target","origin_epoch","base1","base2","base3","equal","stack"]
  w=csv.writer(dst,lineterminator="\n");w.writerow(["symbol","horizon_hours","target","origin_epoch","recipe","transformed_prediction","prediction"])
  n=0
  for row in r:
   s,h,t,o=row[:4];key=s,int(h),t,int(o);w.writerow([s,h,t,o,recipes[0],"",format(refs[key],".17e")])
   for name,z in zip(recipes[1:],map(float,row[4:])):
    assert math.isfinite(z);v=max(math.exp(z),1e-12) if t=="rv" else max(math.expm1(z),0.)
    w.writerow([s,h,t,o,name,format(z,".17e"),format(v,".17e")])
   n+=1
 assert n==157926
 print(f"PASS_C057_ADAPTER {n} zero assessment")
if __name__=="__main__":main()
