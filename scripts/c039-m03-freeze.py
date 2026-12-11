"""Freeze verified predictions and paired support without reading assessment outcomes."""
import csv,pathlib,sys,collections,math,hashlib,statistics
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(path):
 with path.open(newline='') as f:return list(csv.DictReader(f))
def write(n,header,rows):
 with (out/n).open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(rows)
def k(r):return (r['target'],int(r['horizon']),r['family'],r['recipe'])
def task(r):return (r['target'],int(r['horizon']))
a=read(p/'b00/assessment-features.csv');assert len(a)==598 and all('actual_pp' not in r for r in a)
av={(task(r),r['origin_et_month']):r for r in a};assert len(av)==598
roster=read(pathlib.Path('campaigns/038-inflation-tournament/C039-execution-roster.csv'));assert len(roster)==209
routes={k(r):r['execution_route'] for r in roster};assert len(routes)==209
prior=p/'stage/reused-predictions.csv'
assert hashlib.sha256(prior.read_bytes()).hexdigest()=='7c1613ac2ea2eea014e5f566c7066d8247eb9e51ac7b8d446e59d8d4f149c85a'
paths=[('reused',prior),('deterministic',p/'stage/deterministic-predictions.csv')]+[(b,p/b/'assessment-predictions.csv') for b in ['a','b','c','d']]
allp={};groups=collections.defaultdict(set);counts=collections.Counter();referr=0.
def refs(r,h):
 x=[float(r['lag'+str(i)]) if r['lag'+str(i)] else None for i in range(2,38)]
 first,latest=next((i,v) for i,v in enumerate(x[:12]) if v is not None)
 out={'zero':0.,'fixed_0p2':.2,'latest':latest,'seasonal':next((v for i,v in enumerate(x) if (h+1+i)%12==0 and v is not None),latest)}
 for n in (3,6,12):
  vals=[v for v in x[:n] if v is not None];out['mean'+str(n)]=statistics.mean(vals) if vals else latest;out['median'+str(n)]=statistics.median(vals) if vals else latest
 vals=sorted(v for v in x[:12] if v is not None);trim=len(vals)//10;out['trimmed12']=statistics.mean(vals[trim:len(vals)-trim])
 last,v=next((i,x[i]) for i in range(11,-1,-1) if x[i] is not None);out['drift12']=latest if last==first else latest+(latest-v)/(last-first)*(h+1+first)
 return out
for source,path in paths:
 rows=read(path);assert len(rows)=={'reused':3397,'deterministic':1088,'a':4650,'b':1561,'c':594,'d':872}[source]
 for r in rows:
  assert 'actual_pp' not in r;g=k(r);o=r['origin_et_month'];assert g in routes and (g[:2],o) in av and (g,o) not in allp
  assert routes[g]==({'reused':'reuse_verified_C028','deterministic':'deterministic_reference'}.get(source,'new_fixed_cutoff_fit'))
  pred=float(r['prediction_pp']);assert math.isfinite(pred)
  if g[2]=='b01':
   e=abs(pred-refs(av[g[:2],o],g[1])[g[3]]);assert e<1e-10;referr=max(referr,e);counts['reference_replay']+=1
  allp[g,o]=(r['prediction_pp'],source);groups[g].add(o)
assert len(allp)==12162 and set(groups)==set(routes)
missing=[];support=[];common={};full={}
for t in sorted({g[:2] for g in groups}):
 full[t]={o for (tt,o) in av if tt==t};common[t]=set.intersection(*(v for g,v in groups.items() if g[:2]==t))
 for g,origins in sorted(groups.items()):
  if g[:2]!=t:continue
  support.append([*g,len(origins),len(full[t]),len(common[t]),min(origins),max(origins),len(full[t]-origins)])
  for o in sorted(full[t]-origins):
   assert g[2] in ('f03','n02','n03','n04')
   missing.append([*g,o,'missing_joint_lag2' if g[2]=='f03' else 'missing_original_contiguous_lag2_window'])
assert len(missing)==328 and sum(x[-1]=='missing_joint_lag2' for x in missing)==4
un=read(p/'d/unavailable.csv')
assert {(k(r),r['origin']) for r in un}=={(tuple(r[:4]),r[4]) for r in missing if r[-1]!='missing_joint_lag2'}
for row in missing:
 if row[-1]=='missing_joint_lag2':
  t,h,f,r,o,_=row;assert any(not av[(tt,h),o]['lag2'] for tt in ['PCPI_SA_FIRST_VINTAGE_MOM','PCPIX_SA_FIRST_VINTAGE_MOM'])
write('point-predictions.csv',['target','horizon','family','recipe','origin_et_month','prediction_pp','source'],[[*g,o,*v] for (g,o),v in sorted(allp.items())])
write('support.csv',['target','horizon','family','recipe','n','full_n','common_n','first_origin','last_origin','missing_n'],support)
write('unavailable.csv',['target','horizon','family','recipe','origin_et_month','reason'],missing)
write('common-keys.csv',['target','horizon','origin_et_month'],[[*t,o] for t in sorted(common) for o in sorted(common[t])])
write('assessment-keys.csv',['target','horizon','origin_et_month'],[[*t,o] for t,o in sorted(av)])
prob=read(p/'cal/probabilistic-predictions.csv');assert len(prob)==2392 and 'actual_pp' not in prob[0]
q=read(p/'b/quantile-predictions.csv');assert len(q)==1196 and 'actual_pp' not in q[0]
pg=collections.defaultdict(set);qg=collections.defaultdict(set)
for r in prob:
 t=task(r);o=r['origin_et_month'];g=(*t,r['recipe'],r['distribution']);assert o in full[t] and o not in pg[g];pg[g].add(o)
 point=('b01','zero') if r['recipe']=='zero' else ('m01','cpi_ridge10')
 assert float(r['point_pp'])==float(allp[(*t,*point),o][0])
for r in q:
 g=k(r);o=r['origin'];assert o in groups[g] and o not in qg[g];qg[g].add(o);assert abs(float(r['q50'])-float(allp[g,o][0]))<1e-12
assert len(pg)==40 and len(qg)==20
assert all(v==full[g[:2]] for g,v in pg.items()) and all(v==full[g[:2]] for g,v in qg.items())
for name,src in [('probabilistic-predictions.csv',p/'cal/probabilistic-predictions.csv'),('distribution-parameters.csv',p/'cal/distribution-parameters.csv'),('residuals.csv',p/'cal/residuals.csv'),('quantile-predictions.csv',p/'b/quantile-predictions.csv')]:
 (out/name).write_bytes(src.read_bytes())
ab=read(pathlib.Path('campaigns/038-inflation-tournament/M01-contrasts.csv'))
contrasts=[];keys=[];seen=set()
def add(t,track,loss,name,nf,nr,cf,cr,origins):
 ident=(*t,track,loss,nf,nr,cf,cr);assert ident not in seen;seen.add(ident)
 cid=f'C{len(contrasts)+1:04d}';contrasts.append([cid,*t,track,loss,name,nf,nr,cf,cr,len(origins)])
 keys.extend([cid,o] for o in sorted(origins))
for t in sorted(full):
 names=sorted(g[2:] for g in groups if g[:2]==t)
 for f,r in names:
  for cf,cr in [('b01','latest'),('b01','mean12')]:
   if (f,r)==(cf,cr) or ((f,r)==('b01','latest') and cr=='mean12'):continue
   add(t,'point','absolute_error','vs_'+cr,f,r,cf,cr,groups[(*t,f,r)]&groups[(*t,cf,cr)])
 for r in ab:
  new=(r['new_family'],r['new_recipe']);ctrl=(r['control_family'],r['control_recipe'])
  if new in names and ctrl in names:
   add(t,'point','absolute_error',r['contrast'],*new,*ctrl,groups[(*t,*new)]&groups[(*t,*ctrl)])
 for recipe,dist in [('zero','gaussian'),('cpi_ridge10','empirical'),('cpi_ridge10','gaussian')]:
  for loss in ['crps','brier_positive','brier_ge_point2']:
   add(t,'probability',loss,'vs_zero_empirical',recipe,dist,'zero','empirical',pg[(*t,recipe,dist)]&pg[(*t,'zero','empirical')])
 for f,r in names:
  if (*t,f,r) in qg:add(t,'quantile','mean_pinball','conditional_vs_unconditional',r,'conditional',r,'unconditional',qg[(*t,f,r)])
write('contrasts.csv',['id','target','horizon','track','loss','contrast','new_family','new_recipe','control_family','control_recipe','n'],contrasts)
write('contrast-keys.csv',['id','origin_et_month'],keys)
print('PASS',len(allp),len(groups),len(missing),len(prob),len(q),len(contrasts),len(keys),'reference rows',counts['reference_replay'],'max error',referr,'no assessment outcomes')
print('common support',[(t,len(v)) for t,v in sorted(common.items())]);print('contrast tracks',dict(collections.Counter(r[3] for r in contrasts)))
