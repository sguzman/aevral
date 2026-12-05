# Independent official reference only; never used in production inference.
import csv, math
from pathlib import Path
import torch
from chronos import Chronos2Pipeline
torch.set_num_threads(2)
torch.manual_seed(42)
levels=[.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99]
native={}
with open("results/C024/p05/smoke/chronos/predictions.csv") as f:
    for row in csv.reader(f):
        if row[0]=="output":
            native[tuple(map(int,row[1:4]))]=float(row[4])
assert len(native)==2*21*24
pipe=Chronos2Pipeline.from_pretrained("model",device_map="cpu",torch_dtype=torch.float32)
errors=[]
with torch.inference_mode(), open("reference/chronos/reference.csv","w") as f:
    w=csv.writer(f)
    for n in (72,168):
        x=torch.tensor([15+3*math.sin(2*math.pi*i/24)+.01*i for i in range(n)],dtype=torch.float32)
        q,mean=pipe.predict_quantiles([x],prediction_length=24,quantile_levels=levels)
        v=torch.as_tensor(q[0]).reshape(24,21)
        for i in range(21):
            for j in range(24):
                z=float(v[j,i]); assert math.isfinite(z)
                d=abs(z-native[n,i,j]); errors.append(d)
                w.writerow([n,i,j,z,d])
mx=max(errors); avg=sum(errors)/len(errors)
print(f"count={len(errors)} max_abs={mx:.12g} mean_abs={avg:.12g}")
ok=mx<=.01 and avg<=.001
Path("reference/chronos/status.txt").write_text("pass\n" if ok else "parity_failed\n")
assert ok,"Frozen reference parity tolerance exceeded"
