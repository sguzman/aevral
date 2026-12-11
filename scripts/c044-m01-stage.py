"""Stage only mature nonassessment component labels for C044 Rust fits."""
import csv,sys,pathlib,hashlib,collections
from decimal import Decimal,localcontext
p,t,out=map(pathlib.Path,sys.argv[1:4])
assert hashlib.sha256(t.read_bytes()).hexdigest()=='9b8ef668d2849e30b994a15733f445f75253f108028b78c97ed2e86dd0432251'
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def mi(s):return int(s[:4])*12+int(s[5:7])-1
hist=read(p);assert len(hist)==3118
eligible=[r for r in hist if r['partition']!='assessment' and r['target_available_et_date']<'2021-01-01' and r['history_complete']=='1' and r['component_label_complete']=='1']
assert len(eligible)==2418
wanted={(r['target'],mi(r['reference_month'])-j) for r in eligible for j in range(16)}
labels={}
with t.open(newline='') as f:
 for r in csv.DictReader(f):
  k=r['target'],mi(r['reference_month'])
  if k not in wanted:continue
  assert r['status']=='matched' and r['conservative_available_et_date']<'2021-01-01' and k not in labels
  labels[k]=(r['conservative_available_et_date'],Decimal(r['index_derived_mom_pp']))
assert set(labels)==wanted
with out.open('w',newline='') as f,localcontext() as ctx:
 ctx.prec=50
 w=csv.writer(f,lineterminator='\n');w.writerow(['target','horizon','origin_et_month','actual_pp','a16','d8','d4','d2','d1'])
 for r in eligible:
  a=[labels[r['target'],mi(r['reference_month'])-j] for j in range(16)]
  assert a[0][0]==r['target_available_et_date'] and all(d<=a[0][0] for d,v in a)
  x=[v for d,v in a];m=[sum(x[:s])/s for s in (1,2,4,8,16)]
  c=[m[4],m[3]-m[4],m[2]-m[3],m[1]-m[2],m[0]-m[1]]
  assert abs(sum(c)-x[0])<Decimal('1e-35')
  w.writerow([r['target'],r['horizon'],r['origin_et_month'],x[0],*c])
print('PASS 2418 mature training labels only')
