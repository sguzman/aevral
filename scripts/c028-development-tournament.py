"""B04 strict matched development tournament, never reads assessment data."""
import csv,math,sys,pathlib,json,random,hashlib
from collections import defaultdict,Counter
from statistics import fmean
def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def write(path,fields,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def percentile(x,p):
    x=sorted(x);i=p*(len(x)-1);lo=int(i);hi=min(lo+1,len(x)-1);return x[lo]+(i-lo)*(x[hi]-x[lo])
def check_manifest(root):
    for line in (root/"EVIDENCE.sha256").read_text().splitlines():
        digest,name=line.split(maxsplit=1);name=name.strip().lstrip("*")
        assert pathlib.Path(name).name==name
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
def key(r):
    return (r["target"],int(r["horizon"]),r.get("origin_et_month",r.get("origin")))
def main():
    assert len(sys.argv)==7,"usage: cohort_csv b01 b02 b03a b03b out"
    cohort=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[6]);out.mkdir(parents=True,exist_ok=True)
    sources=list(zip(["b01","b02","b03a","b03b"],map(pathlib.Path,sys.argv[2:6]),[12,16,22,8]))
    keys={key(r):r["development_fold"] for r in read(cohort) if r["partition"]=="development"}
    assert len(keys)==840
    groups=defaultdict(list)
    for k in sorted(keys):groups[k[:2]].append(k)
    assert len(groups)==10 and all(len(v)==84 for v in groups.values())
    assert all(Counter(keys[k] for k in v)=={"D1":36,"D2":24,"D3":24} for v in groups.values())
    actual={};allp=defaultdict(dict);exclusions=[];reported={}
    for family,root,expected in sources:
        check_manifest(root)
        for r in read(root/"development-predictions.csv"):
            k=key(r);assert k in keys and keys[k]==r["fold"]
            p,y=float(r["prediction_pp"]),float(r["actual_pp"]);assert math.isfinite(p) and math.isfinite(y)
            assert abs(actual.setdefault(k,y)-y)<1e-12
            model=(family,r["recipe"]);bucket=allp[(k[:2],model)]
            assert k not in bucket;bucket[k]=p-y
        for r in read(root/"development-metrics.csv"):
            rk=((r["target"],int(r["horizon"])),(family,r["recipe"]),r["fold"])
            assert rk not in reported;reported[rk]=r
        recipes={m for (_,m) in allp if m[0]==family}
        # A failed recipe can have no predictions at all. Recover IDs from fit logs.
        if family in ("b02","b03b"):
            for r in read(root/"fits.csv"):
                recipes.add((family,r["recipe"]))
        assert len(recipes)==expected,(family,len(recipes),expected)
        for g,ks in groups.items():
            for m in sorted(recipes):
                bucket=allp.get((g,m),{})
                if set(bucket)!=set(ks):
                    exclusions.append({"target":g[0],"horizon":g[1],"family":family,"recipe":m[1],"n":len(bucket),"reason":"incomplete_development_coverage"})
                    continue
                for fold in ["D1","D2","D3","ALL"]:
                    es=[bucket[k] for k in ks if fold=="ALL" or keys[k]==fold]
                    r=reported[(g,m,fold)]
                    assert len(es)==int(r["n"])
                    for col,v in [("mae_pp",fmean(map(abs,es))),("rmse_pp",math.sqrt(fmean(e*e for e in es))),("bias_pp",fmean(es))]:
                        assert abs(float(r[col])-v)<1e-10,(g,m,fold,col)
    assert set(actual)==set(keys)
    rankings=[];selected=[];foldrank=[]
    for g,ks in sorted(groups.items()):
        ms={m:[bucket[k] for k in ks] for (gg,m),bucket in allp.items() if gg==g and set(bucket)==set(ks)}
        assert ms
        order=sorted(ms,key=lambda m:(fmean(map(abs,ms[m])),m))
        base=next(m for m in order if m[0]=="b01")
        best={f:next(m for m in order if m[0]==f) for f in ["b01","b02","b03a","b03b"] if any(m[0]==f for m in order)}
        chosen=set(best.values())|{("b01","fixed_0p2"),("b01","latest")}
        assert chosen<=set(ms)
        rng=random.Random(20261209+g[1]+(1000 if "PCPIX" in g[0] else 0));block=max(12,g[1]);n=len(ks)
        samples=[]
        for _ in range(2000):
            ids=[]
            while len(ids)<n:
                start=rng.randrange(n);ids.extend((start+i)%n for i in range(block))
            samples.append(ids[:n])
        ranks={}
        for f in ["D1","D2","D3"]:
            ix=[i for i,k in enumerate(ks) if keys[k]==f]
            ordered=sorted(ms,key=lambda m:(fmean(abs(ms[m][i]) for i in ix),m))
            ranks[f]={m:i+1 for i,m in enumerate(ordered)}
            for m in ordered:foldrank.append(dict(target=g[0],horizon=g[1],fold=f,family=m[0],recipe=m[1],rank=ranks[f][m],mae_pp=fmean(abs(ms[m][i]) for i in ix)))
        for i,m in enumerate(order,1):
            es=ms[m];diff=[abs(a)-abs(b) for a,b in zip(es,ms[base])]
            draws=[fmean(diff[j] for j in ids) for ids in samples]
            fs={f:fmean(abs(e) for k,e in zip(ks,es) if keys[k]==f) for f in ranks}
            rankings.append(dict(target=g[0],horizon=g[1],family=m[0],recipe=m[1],rank=i,n=n,mae_pp=fmean(map(abs,es)),rmse_pp=math.sqrt(fmean(e*e for e in es)),bias_pp=fmean(es),worst_fold_mae_pp=max(fs.values()),mean_fold_rank=fmean(r[m] for r in ranks.values()),baseline=base[1],delta_mae_pp=fmean(diff),block_months=block,ci_low_pp=percentile(draws,.025),ci_high_pp=percentile(draws,.975),wins=sum(d<0 for d in diff),ties=sum(d==0 for d in diff),losses=sum(d>0 for d in diff)))
            if m in chosen:
                selected.append(dict(target=g[0],horizon=g[1],family=m[0],recipe=m[1],overall_winner=int(i==1),family_winner=int(best.get(m[0])==m),fixed_control=int(m in {("b01","fixed_0p2"),("b01","latest")}),development_rank=i))
    write(out/"rankings.csv",list(rankings[0]),rankings)
    write(out/"fold-rankings.csv",list(foldrank[0]),foldrank)
    write(out/"selection.csv",list(selected[0]),selected)
    write(out/"exclusions.csv",["target","horizon","family","recipe","n","reason"],exclusions)
    summary=dict(development_keys=len(keys),complete_recipe_groups=len(rankings),excluded_recipe_groups=len(exclusions),matched_predictions=sum(r["n"] for r in rankings),selected_recipe_groups=len(selected),assessment_outcomes_read=False,trained_parameters=0)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS B04",json.dumps(summary,sort_keys=True))
if __name__=="__main__":main()
