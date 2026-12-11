import csv, pathlib, sys, math, collections, fractions
p=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def group(r):return tuple(r[k] for k in ('target','horizon','family','recipe'))
roster=read('campaigns/038-inflation-tournament/C039-execution-roster.csv')
support=read(p/'support.csv'); rows=read(p/'point-predictions.csv')
assert len(roster)==len(support)==209 and len(rows)==12162
expected={group(r) for r in roster}
assert len(expected)==209 and expected=={group(r) for r in support}
pred=collections.defaultdict(dict)
for r in rows:
    assert set(r)=={'target','horizon','family','recipe','origin_et_month','prediction_pp','source'}
    g=group(r);o=r['origin_et_month'];v=float(r['prediction_pp'])
    assert g in expected and o not in pred[g] and math.isfinite(v)
    pred[g][o]=v
assert set(pred)==expected
def keys(name):
    d=collections.defaultdict(set)
    for r in read(p/name):
        t=(r['target'],r['horizon']);o=r['origin_et_month']
        assert o not in d[t];d[t].add(o)
    return d
full=keys('assessment-keys.csv');common=keys('common-keys.csv')
assert sum(map(len,full.values()))==598 and len(full)==10
for t in full:
    assert common[t]==set.intersection(*(set(pred[g]) for g in expected if g[:2]==t))
for r in support:
    g=group(r);o=set(pred[g])
    assert o<=full[g[:2]] and len(o)==int(r['n']) and len(full[g[:2]])==int(r['full_n'])
    assert len(common[g[:2]])==int(r['common_n']) and len(full[g[:2]]-o)==int(r['missing_n'])
    assert min(o)==r['first_origin'] and max(o)==r['last_origin']
m=read('campaigns/040-inflation-ensembles/membership.csv');ens=collections.defaultdict(dict)
for r in m:
    g=group(r);e=(*g[:2],r['ensemble']);w=fractions.Fraction(int(r['weight_num']),int(r['weight_den']))
    assert g in expected and g not in ens[e] and w>0
    ens[e][g]=w
ids={'all_models','all_families','classical_models','classical_families','full_models','full_families','advanced_families'}
assert len(m)==1076 and set(ens)=={(*t,e) for t in full for e in ids}
with open(out/'ensemble-support.csv','w',newline='') as f,open(out/'ensemble-keys.csv','w',newline='') as k:
    w=csv.writer(f);w.writerow(['target','horizon','ensemble','members','families','n','full_n','common_n'])
    kw=csv.writer(k);kw.writerow(['target','horizon','ensemble','origin_et_month'])
    for e,mem in sorted(ens.items()):
        t=e[:2];kind=e[2];gs={g for g in expected if g[:2]==t}
        if kind.startswith('classical'):gs={g for g in gs if g[2].startswith('b')}
        if kind.startswith('full'):gs={g for g in gs if set(pred[g])==full[t]}
        if kind.startswith('advanced'):gs={g for g in gs if not g[2].startswith('b')}
        assert gs==set(mem) and sum(mem.values())==1
        fs=collections.Counter(g[2] for g in gs)
        for g,v in mem.items():assert v==fractions.Fraction(1,len(fs)*fs[g[2]] if kind.endswith('families') else len(gs))
        o=set.intersection(*(set(pred[g]) for g in gs))
        assert common[t]<=o<=full[t]
        w.writerow([*e,len(gs),len(fs),len(o),len(full[t]),len(common[t])])
        kw.writerows([*e,x] for x in sorted(o))
with open(out/'duplicate-sequences.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['target','horizon','family_a','recipe_a','family_b','recipe_b'])
    for t in sorted(full):
        gs=sorted(g for g in expected if g[:2]==t)
        for i,a in enumerate(gs):
            for b in gs[i+1:]:
                if pred[a]==pred[b]:w.writerow([*t,*a[2:],*b[2:]])
print('PASS',len(rows),len(expected),len(ens),len(m))
