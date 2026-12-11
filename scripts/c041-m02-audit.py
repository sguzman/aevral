import csv,sys,pathlib,math,collections
from fractions import Fraction
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
def read(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def group(r):return tuple(r[k] for k in ('target','horizon','family','recipe'))
def ensemble(r):return tuple(r[k] for k in ('target','horizon','ensemble'))
pred=collections.defaultdict(dict)
for r in read(p/'point-predictions.csv'):
    g=group(r);o=r['origin_et_month'];assert o not in pred[g]
    pred[g][o]=float(r['prediction_pp'])
mem=collections.defaultdict(dict)
for r in read('results/C041/m01/membership.csv'):
    e=ensemble(r);g=group(r);assert g not in mem[e]
    mem[e][g]=Fraction(int(r['weight_num']),int(r['weight_den']))
locked=collections.defaultdict(set)
for r in read('campaigns/041-inflation-diversity/assessment-keys.csv'):locked[ensemble(r)].add(r['origin_et_month'])
expected={}
for e,m in mem.items():
    assert sum(m.values())==1
    assert locked[e]==set.intersection(*(set(pred[g]) for g in m))
    for o in locked[e]:
        expected[(*e,o)]=math.fsum(float(w)*pred[g][o] for g,w in m.items())
assert len(expected)==3526
seen=set();err=0.0
for r in read(out/'ensemble-predictions.csv'):
    k=(*ensemble(r),r['origin_et_month']);assert k not in seen
    v=float(r['prediction_pp']);d=abs(v-expected[k]);assert math.isfinite(v) and d<=1e-12
    err=max(err,d);seen.add(k)
assert seen==set(expected)
print(f'PASS 70 240 {len(seen)} max_error={err:.17g}')
