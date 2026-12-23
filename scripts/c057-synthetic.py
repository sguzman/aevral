"""Synthetic C057 chronological integration test."""
import csv,importlib.util,math,pathlib,random,subprocess,sys,tempfile
from contextlib import redirect_stdout
from io import StringIO
def main():
 spec=importlib.util.spec_from_file_location("replay",pathlib.Path(__file__).with_name("c057-replay.py"))
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rng=random.Random(57)
 with tempfile.TemporaryDirectory() as d:
  root=pathlib.Path(d);p=root/"blind.csv";out=root/"model";out.mkdir()
  with p.open("w",newline="") as f:
   w=csv.writer(f,lineterminator="\n");w.writerow(m.HEADER)
   for s in m.SY:
    for part in ("train","development"):
     for h in m.HS:
      years=(2020,2021,2022,2023) if part=="train" else (2024,)
      import datetime as dt
      for year in years:
       start=int(dt.datetime(year,3,1,tzinfo=dt.timezone.utc).timestamp())
       for i in range(80):
        o=start+i*3600;x=[]
        for k in range(4):x.extend([rng.uniform(-.02,.02),rng.uniform(1e-6,.01),rng.uniform(10,1000),rng.randrange(10,1000)])
        y=[.01,rng.uniform(1e-6,.01),rng.uniform(10,1000),rng.randrange(10,1000)] if part=="train" else [0]*4
        w.writerow([s,part,h,o,o//3600%24,(o//86400+3)%7,*x,*y])
  subprocess.run([sys.argv[1],str(p),str(out)],check=True,stdout=subprocess.DEVNULL)
  old=sys.argv;sys.argv=["replay",str(p),str(out),str(root/"evidence")]
  try:
   with redirect_stdout(StringIO()) as b:m.main()
   assert "PASS_C057_REPLAY" in b.getvalue()
  finally:sys.argv=old
 print("PASS_C057_SYNTHETIC_INTEGRATION")
if __name__=="__main__":main()
