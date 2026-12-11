"""C044 M00: independent as-of history and metadata-only target support gate."""
import csv,sys,pathlib,hashlib,collections
from decimal import Decimal,localcontext
v,t,out=map(pathlib.Path,sys.argv[1:4]);out.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def mi(s):return int(s[:4])*12+int(s[5:7])-1
def fmt(m):return f'{m//12:04d}-{m%12+1:02d}'
def key(r):return r['target'],r['horizon'],r['origin_et_month']
def write(name,header,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
co=pathlib.Path('results/C027/s04/monthly-cohort.csv')
assert sha(co)=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert sha(v)=='134daebe433b2a3a4388e1ee660cd072c866e8d41920f808f0db1370c2d979b3'
assert sha(t)=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
C=read(co);assert len(C)==len({key(r) for r in C})==3118
assert collections.Counter(r['partition'] for r in C)=={'train':1440,'development':840,'gap':240,'assessment':598}
# Metadata only: do not interpret the value column.
L={}
with t.open(newline='') as f:
 for r in csv.DictReader(f):
  k=r['target'],mi(r['reference_month']);assert k not in L
  L[k]=r['status'],r['conservative_available_et_date']
assert len(L)==674
wanted={(r['target'].split('_')[0],mi(r['origin_et_month'])-1) for r in C}
H=collections.defaultdict(dict);n=0
with v.open(newline='') as f:
 for r in csv.DictReader(f):
  m=mi(r['vintage_month']);a=mi(r['reference_month']);assert a<m and r['conservative_available_et_date']==fmt(m+1)+'-01';n+=1
  k=r['series'],m
  if k in wanted:
   assert a not in H[k];H[k][a]=Decimal(r['index_level'])
assert n==491790
def coeff(x):
 assert len(x)>=16
 x=x[:16];a=[sum(x[:s])/s for s in (1,2,4,8,16)]
 direct=[a[4],a[3]-a[4],a[2]-a[3],a[1]-a[2],a[0]-a[1]]
 z=list(x);details=[]
 while len(z)>1:
  details.append((z[0]-z[1])/2);z=[(a+b)/2 for a,b in zip(z[::2],z[1::2])]
 pair=z+details[::-1]
 assert all(abs(a-b)<Decimal('1e-35') for a,b in zip(direct,pair))
 assert abs(sum(direct)-x[0])<Decimal('1e-35')
 return direct
cutoffs=[('D1','2012-01-01'),('D2','2015-01-01'),('D3','2017-01-01'),('assessment','2021-01-01')]
rows=[];support=collections.Counter();fit=collections.Counter();checks=0;complete=0
with localcontext() as ctx:
 ctx.prec=50
 for pattern in ([Decimal(i) for i in range(16)],[Decimal(1)]*16,[Decimal((-1)**i) for i in range(16)]):
  assert coeff(pattern)==coeff(pattern+[Decimal('99999')]*16)
  assert coeff(pattern)==coeff(pattern+[Decimal('-99999')])
 for r in sorted(C,key=key):
  target,h,origin=key(r);o=mi(origin);ref=mi(r['reference_month']);available=r['target_available_et_date'];assert ref==o+int(h)-1 and r['source_vintage']==fmt(o-1)
  assert L[target,ref]==('matched',available)
  hist=H[target.split('_')[0],o-1];x=[]
  for j in range(16):
   a=o-2-j
   x.append(100*(hist[a]/hist[a-1]-1) if a in hist and a-1 in hist else None)
  assert ''.join('1' if z is not None else '0' for z in x[:12])==r['lag_mask_newest_first'];checks+=12
  ok=all(z is not None for z in x)
  # Assessment eligibility independent of future outcomes; do not inspect component metadata on assessment rows.
  label_ok=None if r['partition']=='assessment' else all((q:=L.get((target,ref-j))) is not None and q[0]=='matched' and q[1] and q[1]<=available for j in range(16))
  w=coeff(x) if ok else [None]*5
  if ok:complete+=1;assert w==coeff(x+[Decimal('99999')])
  rows.append([*key(r),r['partition'],r['development_fold'],r['reference_month'],available,r['source_vintage'],int(ok),'' if label_ok is None else int(label_ok),*[str(z) if z is not None else '' for z in x+w]])
  support[target,h,r['partition'],r['development_fold'],int(ok),'' if label_ok is None else int(label_ok)]+=1
  for fold,cut in cutoffs:
   train=r['partition']!='assessment' and origin+'-01'<cut and available<cut
   test=(r['partition']=='assessment' if fold=='assessment' else r['partition']=='development' and r['development_fold']==fold)
   if train:fit[target,h,fold,cut,'train',int(ok and label_ok)]+=1
   if test:fit[target,h,fold,cut,'predict',int(ok)]+=1
assert checks==37416
write('history.csv',['target','horizon','origin_et_month','partition','fold','reference_month','target_available_et_date','source_vintage','history_complete','component_label_complete',*[f'lag{j}' for j in range(2,18)],'a16','d8','d4','d2','d1'],rows)
write('support.csv',['target','horizon','partition','fold','history_complete','component_label_complete','n'],[(*k,n) for k,n in sorted(support.items(),key=lambda z:str(z[0]))])
write('fit-support.csv',['target','horizon','fold','cutoff','role','eligible','n'],[(*k,n) for k,n in sorted(fit.items())])
print('PASS',len(C),checks,complete,'zero fitted models; no assessment target magnitudes used')
