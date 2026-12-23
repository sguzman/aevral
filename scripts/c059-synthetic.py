"""Synthetic C059 checks without network access."""
import importlib.util,math,pathlib,sys,tempfile,subprocess
p=pathlib.Path(__file__).parent
def load(n):
 spec=importlib.util.spec_from_file_location(n,p/(n+".py"));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
live=load("c059-live");init=load("c059-init")
a=[(300*i,100.,10.,2) for i in range(2017)]
x,v=live.livefeatures(a,1700002800)
assert len(x)==20 and v==0 and x[1]==math.log(1e-12)
b=a.copy();b[-1]=(b[-1][0],101.,10.,2)
assert live.variance(b)>0
assert init.clock(1700002800)==live.m.clock(1700002800)
with tempfile.TemporaryDirectory() as d:
 p=pathlib.Path(d);train=p/"train.csv";model=p/"model.csv"
 with train.open("w") as f:
  f.write(",".join([f"x{i}" for i in range(20)]+["y"])+"\n")
  for i in range(200):f.write(",".join(str(math.sin(i*(j+1)*.01)) for j in range(20))+","+str(math.cos(i*.02))+"\n")
 subprocess.run([sys.argv[1],str(train),str(model)],check=True)
 init.verify(train,model,p/"meta.json")
print("PASS_C059_SYNTHETIC")
