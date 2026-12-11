import sys, pathlib, hashlib, zipfile, io
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
out=pathlib.Path(sys.argv[2] if len(sys.argv)>2 else '/mnt/data/c038-m00');out.mkdir(parents=True,exist_ok=True)
archives=[('b01','input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f','b01/'),('b02','c028-b02.zip','d08fd4ad3378cfaf4e59321a15a01336c13e12528ab6ac7dab5dc98b06bf5c3f',''),('b03a','c028-b03a.zip','f86df6b112f71b358e6e4fb22a042a96936ebfad15bd20383caec8f6b89756cf',''),('b03b','c028-b03b.zip','5f954eb366ca5ee36cdfb4fd933abbc126074723ff9e40bcc1c27f823150d402',''),('m01','c030-m01.zip','ea36f7b23fcd11f5a2d2fedfddf118ba231d062b03b5c23f8d7a9baa9809698d',''),('m02','c030-m02.zip','332ba642a012f7aed081780d8712e7604a488f001dbdf9df0ffa53b4478b5e1d',''),('m03','c030-m03.zip','1c6f48d334c8c480a67fe0c1a377b1fb5c6c10d904284bf30ded2b0a1032e45e',''),('m04','c030-m04.zip','5f962780f6d7b411f82edad9d8a5885a49a608c287e0fb553d902ea818ad0c9e','')]
archives += [('f01','c031-m01.zip','d3b85de204c8c76bf3177f0e495b3932bc933078036af1913a3acc1fc5df1317',''),('f02','c031-m02.zip','a2b50e8ce7339d307c28fdd99c7fca2358f7fbcb0523e5b5f03a2bc59c4818d7',''),('f03','c031-m03.zip','f0834e60e68e77bf82e850de4f48039de88b24780f65899c797df24431acd446',''),('f04','c031-m04.zip','46a037a06490966efd05e749649079baa93e9e42e5008a7400126feb06ca2216','')]
archives += [('t01','c032-m01.zip','db21a7f0c0c2d1825d7032fbfee06b82012fb457f138e707cdc365d1696742e2',''),('t02','c032-m02.zip','1d6cc50406c8a70779c8ee2ac59b79d0c88669210053db36b71762ee8d702830',''),('t03','c032-m03.zip','63918504b4e509db327d53931a97f6e250c3ef93376be5a117b7c600267775e1',''),('t04','c032-m04.zip','df6bf392125ae2ce310bef6f8508f0c282783e589288250c6c47fee60e64c115','')]
archives += [('n01','c033-m01.zip','24d08e57326bf24fa44d638dd0708ac7e8cf490777987302ec1f6e243274f7ac',''),('n02','c033-m02.zip','d21b70bbcfbb6b9eff688494c682038065e81a0da0214cb06dad26dbfb60689a',''),('n03','c033-m03.zip','276bddc6ae59528a4bb595a7b93bc05f141a3d519eccf4fac09d6d53faa49cb5',''),('n04','c033-m04.zip','77c9f09245953e62613b7163e7335cb9257b764ef690f8bbc551c5f2140a876f','')]
archives += [('p01','c035-m02.zip','9c24eb93eedbc90a6a879e757bc0a5623a9fc9617fc599859396adca5b72e043','')]
import csv
with open('results/C036/m02-b/artifact.csv',newline='') as f: registry=list(csv.DictReader(f))
assert len(registry)==1
assert (p/'c036-m02-b.zip').stat().st_size==int(registry[0]['zip_bytes'])
archives += [('q01','c036-m02-b.zip',registry[0]['sha256'],'')]
frames=[]
for family,name,sha,prefix in archives:
 b=(p/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha,(family,'zip hash')
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  for line in z.read(prefix+'EVIDENCE.sha256').decode().splitlines():
   h,n=line.split();assert hashlib.sha256(z.read(prefix+n)).hexdigest()==h,(family,n)
  a=pd.read_csv(z.open(prefix+'development-predictions.csv'),float_precision='round_trip').rename(columns={'origin_et_month':'origin'});a['family']=family;frames.append(a[['target','horizon','fold','origin','family','recipe','prediction_pp','actual_pp']])
  if family=='b01':
   lab=pd.read_csv(z.open('b00/preassessment.csv'),float_precision='round_trip');lab=lab[lab.partition=='development'].rename(columns={'origin_et_month':'origin','development_fold':'fold'});lab=lab.set_index(['target','horizon','fold','origin']).actual_pp;assert len(lab)==840 and lab.index.is_unique
D=pd.concat(frames,ignore_index=True)
# Verify C035 original controls before dropping duplicates, then verify the six new controls against C035.
key=['target','horizon','fold','origin']
pairs=[];controls=[]
p01=D[D.family=='p01'];q01=D[D.family=='q01']
for r in sorted(p01.recipe.unique()):
 if not r.startswith(('cpi_ppi_','expanded_')):continue
 old=r.replace('cpi_ppi_','cpi_').replace('expanded_','combined_')
 a=p01[p01.recipe==old].set_index(key).sort_index()
 fam='m01' if '_ridge' in old else 't02'
 b=D[(D.family==fam)&(D.recipe==old)].set_index(key).sort_index()
 assert len(a)==len(b)==840 and a.index.equals(b.index)
 assert np.max(np.abs(a.prediction_pp-b.prediction_pp))<=1e-12
 assert np.max(np.abs(a.actual_pp-b.actual_pp))<=1e-12
for r in sorted(q01.recipe.unique()):
 if not r.startswith(('cpi_spf_','expanded_spf_')):continue
 old=r.replace('cpi_spf_','cpi_').replace('expanded_spf_','expanded_')
 a=q01[q01.recipe==r].set_index(key).sort_index()
 b=q01[q01.recipe==old].set_index(key).sort_index()
 c=p01[p01.recipe==old].set_index(key).sort_index()
 assert len(a)==len(b)==len(c)==840 and a.index.equals(b.index) and b.index.equals(c.index)
 err=np.max(np.abs(c.prediction_pp-b.prediction_pp));assert err<=1e-12,(old,err)
 assert np.max(np.abs(a.actual_pp-b.actual_pp))<=1e-12 and np.max(np.abs(c.actual_pp-b.actual_pp))<=1e-12
 controls.append(['p01',old,len(c),err])
assert len(controls)==6
D=D[((D.family!='p01')|D.recipe.str.startswith(('cpi_ppi_','expanded_')))&((D.family!='q01')|D.recipe.str.startswith(('cpi_spf_','expanded_spf_')))].copy()
k=['target','horizon','fold','origin'];gk=['target','horizon','family','recipe'];assert not D.duplicated(gk+['fold','origin']).any();assert set(D.set_index(k).index)==set(lab.index);assert np.max(np.abs(D.actual_pp.to_numpy()-lab.reindex(D.set_index(k).index).to_numpy()))<1e-12
assert np.isfinite(D[['actual_pp','prediction_pp']]).all().all();D['err']=D.prediction_pp-D.actual_pp;D['ae']=D.err.abs();D['sq']=D.err**2
# M00 support lock and previously verified pooled tournament.
root=pathlib.Path('results/C037/m00')
for line in (root/'EVIDENCE.sha256').read_text().splitlines():
 h,n=line.split();assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
summary=__import__('json').loads((root/'summary.json').read_text())
assert summary['fits']==0 and not summary['actual_values_parsed'] and not summary['scores_parsed']
assert summary['development_keys']==840 and summary['distinct_recipes']==196
tr=pathlib.Path('results/C036/m03')
for line in (tr/'EVIDENCE.sha256').read_text().splitlines():
 h,n=line.split();assert hashlib.sha256((tr/n).read_bytes()).hexdigest()==h
mem=pd.read_csv(root/'slice-membership.csv',dtype={'year':str},float_precision='round_trip')
sup=pd.read_csv(root/'slice-support.csv',dtype={'slice':str})
prior=pd.read_csv(tr/'rankings.csv',float_precision='round_trip')
priorfold=pd.read_csv(tr/'fold-rankings.csv',float_precision='round_trip')
winners=pd.read_csv(tr/'winners.csv',float_precision='round_trip')
assert len(D)==164640 and len(mem)==840 and len(sup)==140 and len(prior)==1960 and len(priorfold)==5880
assert not mem.duplicated(k).any() and set(mem.set_index(k).index)==set(lab.index)
assert not sup.duplicated(['target','horizon','slice_type','slice']).any()
assert not prior.duplicated(gk).any() and not priorfold.duplicated(gk+['fold']).any()
assert not winners.duplicated(['target','horizon']).any()
# Replay all pooled and fold metrics before computing any new slices.
agg=D.groupby(gk).agg(n=('ae','size'),mae_pp=('ae','mean'),rmse_pp=('sq',lambda a:np.sqrt(a.mean())),bias_pp=('err','mean')).sort_index()
ref=prior.set_index(gk).sort_index()
assert agg.index.equals(ref.index) and np.array_equal(agg.n,ref.n)
assert np.max(np.abs(agg[['mae_pp','rmse_pp','bias_pp']].to_numpy()-ref[['mae_pp','rmse_pp','bias_pp']].to_numpy()))<1e-12
af=D.groupby(gk+['fold']).ae.mean().sort_index();rf=priorfold.set_index(gk+['fold']).mae_pp.sort_index()
assert af.index.equals(rf.index) and np.max(np.abs(af-rf))<1e-12
# Prior metrics reproduced; now add independently verified rolling predictions.
registry=pd.read_csv('results/C037/m02/artifact.csv').iloc[0]
raw=(p/'c037-m02.zip').read_bytes();assert len(raw)==int(registry.zip_bytes) and hashlib.sha256(raw).hexdigest()==registry.sha256
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for line in z.read('EVIDENCE.sha256').decode().splitlines():
  h,n=line.split();assert hashlib.sha256(z.read(n)).hexdigest()==h
 R=pd.read_csv(z.open('development-predictions.csv'),float_precision='round_trip')
R['family']='r01';assert len(R)==6720 and not R.duplicated(gk+['fold','origin']).any()
assert set(R.set_index(k).index)==set(lab.index)
assert np.max(np.abs(R.actual_pp.to_numpy()-lab.reindex(R.set_index(k).index).to_numpy()))<1e-12
R['err']=R.prediction_pp-R.actual_pp;R['ae']=R.err.abs();R['sq']=R.err**2
rref=pd.read_csv('results/C037/m02/development-metrics.csv',float_precision='round_trip')
for fold in ['ALL','D1','D2','D3']:
 z=R if fold=='ALL' else R[R.fold==fold]
 v=z.groupby(['target','horizon','recipe']).agg(n=('ae','size'),mae_pp=('ae','mean'),rmse_pp=('sq',lambda a:np.sqrt(a.mean())),bias_pp=('err','mean')).sort_index()
 u=rref[rref.fold==fold].set_index(['target','horizon','recipe']).sort_index()
 assert v.index.equals(u.index) and np.array_equal(v.n,u.n)
 assert np.max(np.abs(v[['mae_pp','rmse_pp','bias_pp']].to_numpy()-u[['mae_pp','rmse_pp','bias_pp']].to_numpy()))<1e-12
D=pd.concat([D,R],ignore_index=True)
assert len(D)==171360 and not D.duplicated(gk+['fold','origin']).any()
assert (D.groupby(gk).size()==84).all() and (D.groupby(['target','horizon']).size()==17136).all()
assert len(D[gk].drop_duplicates())==2040
for path in ['results/C036/m02-a','results/C037/m03','results/C037/m04','results/C037/m02-audit','results/C037/m01']:
 root=pathlib.Path(path)
 # Not all primary run evidence files are committed; verify available manifest members, report archive-only files.
 for line in (root/'EVIDENCE.sha256').read_text().splitlines():
  h,n=line.split()
  if (root/n).is_file():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,(path,n)
q=pd.read_csv('results/C036/m02-a/metrics.csv');prob=pd.read_csv('results/C037/m03/probabilistic-metrics.csv')
assert len(q)==135 and len(prob)==160
# Inventory only explicit recorded fit metadata. Preserve raw column names, not guessed conversions.
archives.append(('r01','c037-m02.zip',registry.sha256,''))
schemas=[];measurements=[];families=[]
fields={'n_train','n_features','n_parameters','parameters','parameter_count','n_params','n_nodes','n_leaves','n_trees','trees','max_depth','depth_limit','mtry','n_components','n_factors','n_nonzero','nonzero','runtime_ms','elapsed_ms','train_ms','fit_ms','seed','epochs','iterations','updates','steps','hidden','hidden_size','n_eval','n_dev','n_train_rows','train_rows'}
for family,name,sha,prefix in archives:
 raw=(p/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  fits=[n for n in z.namelist() if n.startswith(prefix) and n.rsplit('/',1)[-1] in ('fits.csv','ridge-fits.csv')]
  for n in fits:
   with z.open(n) as stream:
    rows=list(csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8')))
   if not rows:continue
   cols=list(rows[0]);available=[c for c in cols if c in fields]
   schemas.append([family,name,n,len(rows),';'.join(cols),';'.join(available)])
   for j,r in enumerate(rows,2):
    for c in available:
     if r[c]!='':measurements.append([family,name,n,j,r.get('target',''),r.get('horizon',''),r.get('fold',''),r.get('recipe',''),r.get('status',''),c,r[c]])
  families.append([family,name,sha,len(raw),len(fits),int((D.family==family).sum()),len(D[D.family==family].recipe.unique())])
pd.DataFrame(families,columns=['family','archive','sha256','zip_bytes','fit_files','matched_predictions','recipes']).to_csv(out/'family-inventory.csv',index=False)
pd.DataFrame(schemas,columns=['family','archive','file','rows','columns','recorded_complexity_fields']).to_csv(out/'fit-schemas.csv',index=False)
pd.DataFrame(measurements,columns=['family','archive','file','csv_row','target','horizon','fold','recipe','status','field','value']).to_csv(out/'fit-measurements.csv',index=False)
D[['target','horizon','fold','origin','family','recipe','prediction_pp','actual_pp']].sort_values(gk+['fold','origin']).to_csv(out/'matched-development.csv',index=False,float_format='%.17g')
pd.DataFrame([['monthly','C028-C037',171360,'monthly endpoint pp','matched'],['quarterly','C036',1020,'quarterly-average annualized pp','separate'],['probabilistic','C037',3360,'monthly endpoint distributions','separate'],['components','C034',0,'unavailable','acquisition timeout; no fits']],columns=['track','campaign','predictions','units','status']).to_csv(out/'tracks.csv',index=False)
print('PASS',len(archives),len(D),len(D[gk].drop_duplicates()),len(schemas),len(measurements),len(q),len(prob),'zero new fits')
