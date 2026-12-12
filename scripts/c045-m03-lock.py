"""C045 outcome-free comparison manifest; use keys only."""
import csv,sys,pathlib,collections
p,o=map(pathlib.Path,sys.argv[1:3]);o.mkdir(parents=True,exist_ok=True)
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(n,h,rows):
 with (o/n).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(h);w.writerows(rows)
D=collections.defaultdict(set)
def add(rows,family=None):
 for r in rows:
  k=(r['target'],int(r['horizon']),family or r['family'],r.get('ensemble',r.get('recipe')))
  v=r['origin_et_month'];assert v not in D[k];D[k].add(v)
add(read(p/'point-predictions.csv'))
for c,m,f in [(40,1,'ensemble'),(41,2,'diversity'),(42,2,'stacking'),(43,2,'regime')]:
 add(read(pathlib.Path(f'results/C{c:03}/m{m:02}/ensemble-predictions.csv')),f)
assert len(D)==543 and sum(map(len,D.values()))==30199
add([r for r in read(pathlib.Path('results/C044/m01/predictions.csv')) if r['fold']=='assessment' and r['recipe'] not in ('component_l1','component_l10')],'wavelet')
assert len(D)==613 and sum(map(len,D.values()))==34021
add(read(pathlib.Path('results/C045/m02/ensemble-predictions.csv')),'hybrid')
assert len(D)==693 and sum(map(len,D.values()))==37949
add([r for r in read(pathlib.Path('results/C045/m02/components.csv')) if r['family']=='augmentation'],'augmentation')
assert len(D)==713 and sum(map(len,D.values()))==39041
common=[];contrasts=[];keys=[]
for t in sorted({k[:2] for k in D}):
 g=sorted(k for k in D if k[:2]==t)
 for d in sorted(set.intersection(*(D[k] for k in g))):common.append((*t,d))
 new=[k for k in g if k[2]=='hybrid'];old=[k for k in g if k[2]!='hybrid'];assert len(new)==8
 pairs=[]
 for a in new:
  for b in old:
   label='vs_plain_base' if b[2]=='ensemble' and b[3]==a[3].rsplit('_',2)[0] else 'vs_fixed_reference' if b[2]=='b01' and b[3] in ('fixed_0p2','latest','mean12') else 'vs_'+b[2]
   pairs.append((a,b,label))
 for base in ('all_families','classical_families'):
  for mode in ('equal','stack'):
   pairs.append(((*t,'hybrid',f'{base}_wave_{mode}'),(*t,'hybrid',f'{base}_raw_{mode}'),'wave_vs_raw'))
  for aug in ('wave','raw'):
   pairs.append(((*t,'hybrid',f'{base}_{aug}_stack'),(*t,'hybrid',f'{base}_{aug}_equal'),'stack_vs_equal'))
 assert len(pairs)==8*len(old)+8
 for a,b,label in pairs:
  k=sorted(D[a]&D[b]);assert k
  i=f'H{len(contrasts)+1:05d}'
  contrasts.append((i,*t,'point','absolute_error',label,*a[2:],*b[2:],len(k)))
  keys.extend((i,d) for d in k)
assert len(contrasts)==5144
write('contrasts.csv',['id','target','horizon','track','loss','contrast','new_family','new_recipe','control_family','control_recipe','n'],contrasts)
write('contrast-keys.csv',['id','origin_et_month'],keys)
write('common-keys.csv',['target','horizon','origin_et_month'],common)
write('support.csv',['target','horizon','family','recipe','n'],[(*k,len(v)) for k,v in sorted(D.items())])
print('PASS',len(D),len(contrasts),len(keys),len(common))
