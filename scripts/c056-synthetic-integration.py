"""Synthetic integration test for the Rust forecast stream and Python replay."""
import csv, hashlib, importlib.util, math, pathlib, random, subprocess, sys, tempfile
import numpy as np
from contextlib import redirect_stdout
from io import StringIO
DEV=1704067200
SYMS=("BTCUSDT","ETHUSDT")
HS=(1,6,24)
TS=("rv","quote","trades")
HEADER=["symbol","partition","horizon_hours","origin_epoch","hour_utc","weekday_utc"]+[f"past_{v}_{h}" for h in (1,6,24,168) for v in ("return","rv","quote","trades")]+["future_return","future_rv","future_quote","future_trades"]
def main():
    rng=random.Random(56)
    spec=importlib.util.spec_from_file_location("c056_replay",pathlib.Path(__file__).with_name("c056-replay.py"))
    replay=importlib.util.module_from_spec(spec);spec.loader.exec_module(replay)
    with tempfile.TemporaryDirectory() as td:
        root=pathlib.Path(td);blind=root/"blind.csv";a=root/"c047.csv";b=root/"c049.csv";model=root/"model";evidence=root/"evidence"
        refs={};prior=[[],[]]
        with blind.open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n");w.writerow(HEADER)
            for si,s in enumerate(SYMS):
                for part,start in (("train",DEV-500*3600),("development",DEV)):
                    for h in HS:
                        for i in range(96):
                            if h==1 and i==43 and si==1:continue
                            o=start+3600*i
                            past=[]
                            for lag in (1,6,24,168):
                                past.extend([rng.uniform(-.03,.03),rng.uniform(1e-6,1e-3),rng.uniform(100,10000),rng.randrange(20,2000)])
                            y=[rng.uniform(-.02,.02),rng.uniform(1e-6,1e-3),rng.uniform(100,10000),rng.randrange(20,2000)] if part=="train" else [0]*4
                            w.writerow([s,part,h,o,o//3600%24,(o//86400+3)%7,*past,*y])
                            if part=="development":
                                for ti,t in enumerate(TS):
                                    v=.001 if ti==0 else 100.
                                    refs[s,h,t,o]=v
                                    recipe=("multiscale" if h==1 else "ridge_l10") if ti==0 else ("seasonal_combined" if h==24 and (si==0 or ti==1) else "seasonal_own")
                                    prior[int(ti!=0)].append([s,h,t,recipe,o,v])
        for p,rows in ((a,prior[0]),(b,prior[1])):
            with p.open("w",newline="") as f:
                w=csv.writer(f,lineterminator="\n");w.writerow(["symbol","horizon_hours","target","recipe","origin_epoch","prediction"]);w.writerows(rows)
        subprocess.run([sys.argv[1],str(blind),str(a),str(b),str(model)],check=True,stdout=subprocess.DEVNULL)
        replay.prior_refs=lambda *_:refs
        old=sys.argv;sys.argv=["c056-replay",str(blind),str(a),str(b),str(model),str(evidence)]
        try:
            with redirect_stdout(StringIO()) as buf:replay.main()
            assert "PASS_C056_REPLAY 90 " in buf.getvalue() and " 7506 zero assessment" in buf.getvalue()
        finally:sys.argv=old
        def module(name,path):
            spec=importlib.util.spec_from_file_location(name,pathlib.Path(__file__).with_name(path))
            m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
        score=module("score","c056-score.py");audit=module("audit","c056-score-replay.py")
        natural=root/"synthetic-natural.csv"
        with blind.open(newline="") as src,natural.open("w",newline="") as dst:
            r=csv.reader(src);w=csv.writer(dst,lineterminator="\\n");w.writerow(next(r))
            for row in r:
                if row[1]=="development":
                    row[22:]=["0.01",str(rng.uniform(1e-6,1e-3)),str(rng.uniform(100,10000)),str(rng.randrange(20,2000))]
                w.writerow(row)
        pin=hashlib.sha256(natural.read_bytes()).hexdigest();score.PIN=pin;audit.PIN=pin
        metrics,tasks,keys,delta,signs,center=score.collect(natural,model/"forecasts.csv")
        m2,t2,c2,v2=audit.collect(natural,model/"forecasts.csv")
        assert len(metrics)==len(m2)==108 and len(keys)==len(c2)==162
        for a,b in zip(metrics,m2):
            assert a[:5]==b[:5] and abs(a[5]-b[5])<=1e-10+1e-8*abs(b[5])
        for j,(key,n,d,constant,sign) in enumerate(c2):
            assert key==keys[j] and sign==signs[j] and abs(d-center[j])<=1e-10+1e-8*abs(d)
            np.testing.assert_allclose(delta[:,j],v2[j],rtol=1e-8,atol=1e-10,equal_nan=True)
    print("PASS_C056_SYNTHETIC_INTEGRATION")
if __name__=="__main__":main()
