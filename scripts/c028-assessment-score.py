"""Score only already-frozen C028 assessment predictions, no fitting or selection."""
import csv,math,hashlib,sys,pathlib,random,json
from collections import defaultdict
from statistics import fmean
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rs):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def pct(v,p):
    v=sorted(v);i=p*(len(v)-1);j=int(i);return v[j]+(i-j)*(v[min(j+1,len(v)-1)]-v[j])
def main():
    assert len(sys.argv)==6,"selection cohort predictions targets out"
    selection,cohort,predictions,targets,out=map(pathlib.Path,sys.argv[1:])
    assert sha(selection)=="1d0914e70b35ad3d0c50ac82ff0140ae1312003e6225d875eb1f2e77bd91ddaf"
    assert sha(cohort)=="338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111"
    assert sha(predictions)=="7c1613ac2ea2eea014e5f566c7066d8247eb9e51ac7b8d446e59d8d4f149c85a"
    assert sha(targets)=="9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251"
    out.mkdir(parents=True,exist_ok=True)
    def group(r):return r["target"],int(r["horizon"])
    groups=defaultdict(list);actual={}
    labels={}
    for r in read(targets):
        k=r["target"],r["reference_month"];assert k not in labels;labels[k]=r
    assert len(labels)==674
    for r in read(cohort):
        if r["partition"]!="assessment":continue
        g=group(r);o=r["origin_et_month"];k=(*g,o);assert k not in actual
        l=labels[(r["target"],r["reference_month"])]
        assert l["status"]=="matched" and l["conservative_available_et_date"]==r["target_available_et_date"]
        assert l["conservative_available_et_date"]>o+"-01"
        y=float(l["index_derived_mom_pp"]);assert math.isfinite(y);actual[k]=y;groups[g].append(o)
    assert len(actual)==598 and len(groups)==10
    chosen=defaultdict(dict)
    for r in read(selection):
        m=r["family"],r["recipe"];g=group(r);assert m not in chosen[g];chosen[g][m]=r
    assert sum(map(len,chosen.values()))==57
    forecasts=defaultdict(dict)
    for r in read(predictions):
        g=group(r);m=r["family"],r["recipe"];o=r["origin_et_month"]
        assert m in chosen[g] and (*g,o) in actual and o not in forecasts[(g,m)]
        p=float(r["prediction_pp"]);assert math.isfinite(p);forecasts[(g,m)][o]=p
    assert sum(map(len,forecasts.values()))==3397
    results=[];joined=[]
    for g,origins in sorted(groups.items()):
        origins=sorted(origins);n=len(origins);assert n=={1:68,3:66,6:63,12:57,24:45}[g[1]]
        base=next(m for m,r in chosen[g].items() if m[0]=="b01" and r["family_winner"]=="1")
        overall=[m for m,r in chosen[g].items() if r["overall_winner"]=="1"];assert len(overall)==1
        errors={}
        for m in chosen[g]:
            bucket=forecasts[g,m];assert set(bucket)==set(origins)
            errors[m]=[bucket[o]-actual[(*g,o)] for o in origins]
            for o,e in zip(origins,errors[m]):
                joined.append(dict(target=g[0],horizon=g[1],origin_et_month=o,family=m[0],recipe=m[1],prediction_pp=bucket[o],actual_pp=actual[(*g,o)],error_pp=e))
        rng=random.Random(20261210+g[1]+(1000 if "PCPIX" in g[0] else 0));block=max(12,g[1]);draws=[]
        for _ in range(2000):
            ix=[]
            while len(ix)<n:
                start=rng.randrange(n);ix.extend((start+i)%n for i in range(block))
            draws.append(ix[:n])
        for m,r in chosen[g].items():
            es=errors[m];diff=[abs(a)-abs(b) for a,b in zip(es,errors[base])]
            ds=[fmean(diff[i] for i in ix) for ix in draws]
            results.append(dict(target=g[0],horizon=g[1],family=m[0],recipe=m[1],development_rank=r["development_rank"],overall_winner=r["overall_winner"],family_winner=r["family_winner"],n=n,mae_pp=fmean(map(abs,es)),rmse_pp=math.sqrt(fmean(e*e for e in es)),bias_pp=fmean(es),baseline=base[1],delta_mae_pp=fmean(diff),ci_low_pp=pct(ds,.025),ci_high_pp=pct(ds,.975),block_observations=block,wins=sum(d<0 for d in diff),ties=sum(d==0 for d in diff),losses=sum(d>0 for d in diff)))
    assert len(results)==57 and len(joined)==3397
    write(out/"assessment-metrics.csv",results);write(out/"joined-assessment.csv",joined)
    summary={"assessment_keys":len(actual),"predictions":len(joined),"recipe_groups":len(results),"development_winners":10,"winner_improvements":sum(r["overall_winner"]=="1" and r["delta_mae_pp"]<0 for r in results),"winner_intervals_strictly_below_zero":sum(r["overall_winner"]=="1" and r["ci_high_pp"]<0 for r in results),"no_assessment_driven_selection":True}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS B05",json.dumps(summary,sort_keys=True))
if __name__=="__main__":main()
