# Official TimesFM reference only; raw head, no optional postprocessing.
import csv, math
from pathlib import Path
import numpy as np
import torch
import timesfm
torch.set_num_threads(2)
torch.manual_seed(42)
native={}
with open("results/C024/p05/smoke/timesfm/predictions.csv") as f:
    for row in csv.reader(f):
        if row[0]=="output":
            native[tuple(map(int,row[1:4]))]=float(row[4])
assert len(native)==480
model=timesfm.TimesFM_2p5_200M_torch.from_pretrained("model",torch_compile=False)
model.compile(timesfm.ForecastConfig(max_context=192,max_horizon=128,normalize_inputs=False,use_continuous_quantile_head=False,force_flip_invariance=False,infer_is_positive=False,fix_quantile_crossing=False))
errors=[]
with torch.inference_mode(),open("reference/timesfm/reference.csv","w") as f:
    w=csv.writer(f)
    for n in (72,168):
        x=np.array([15+3*math.sin(2*math.pi*i/24)+.01*i for i in range(n)],dtype=np.float32)
        _,q=model.forecast(horizon=24,inputs=[x])
        assert q.shape==(1,24,10),q.shape
        for i in range(10):
            for j in range(24):
                z=float(q[0,j,i]);assert math.isfinite(z)
                d=abs(z-native[n,i,j]);errors.append(d)
                w.writerow([n,i,j,z,d])
mx=max(errors);avg=sum(errors)/len(errors)
print(f"count={len(errors)} max_abs={mx:.12g} mean_abs={avg:.12g}")
ok=mx<=.01 and avg<=.001
Path("reference/timesfm/status.txt").write_text("pass\n" if ok else "parity_failed\n")
assert ok,"Frozen reference parity tolerance exceeded"
