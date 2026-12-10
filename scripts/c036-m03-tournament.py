import sys, pathlib, hashlib, zipfile, io
import numpy as np, pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
out=pathlib.Path(sys.argv[2] if len(sys.argv)>2 else '/mnt/data/c035-m03');out.mkdir(parents=True,exist_ok=True)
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
 d=pd.DataFrame({'delta':abs(a.prediction_pp-a.actual_pp)-abs(b.prediction_pp-b.actual_pp),'base':abs(b.prediction_pp-b.actual_pp),'new':abs(a.prediction_pp-a.actual_pp)}).reset_index()
 for (t,h),g in d.groupby(['target','horizon'],sort=True):
  rngpair=np.random.default_rng(20261209)
  diff=g.delta.to_numpy();assert len(diff)==84
  for length in sorted({6,12,24,max(6,h)}):
   ids=[];offset=0
   for f,gg in g.groupby('fold',sort=True):
    n=len(gg);assert n in [24,36];starts=rngpair.integers(0,n,size=(10000,(n+length-1)//length));ids.append(((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+offset);offset+=n
   idx=np.concatenate(ids,axis=1);lo,hi=np.quantile(diff[idx].mean(axis=1),[.025,.975])
   pairs.append([t,h,r,old,length,length==max(6,h),g.base.mean(),g.new.mean(),diff.mean(),lo,hi,int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())])
assert len(controls)==6 and len(pairs)==180
pd.DataFrame(controls,columns=['original_family','recipe','matched_predictions','max_abs_prediction_difference']).to_csv(out/'control-parity.csv',index=False,float_format='%.17g')
pd.DataFrame(pairs,columns=['target','horizon','expanded_recipe','control_recipe','block_months','primary','control_mae','expanded_mae','delta_mae_pp','ci_low_pp','ci_high_pp','wins','ties','losses']).to_csv(out/'spf-paired.csv',index=False,float_format='%.17g')
D=D[((D.family!='p01')|D.recipe.str.startswith(('cpi_ppi_','expanded_')))&((D.family!='q01')|D.recipe.str.startswith(('cpi_spf_','expanded_spf_')))].copy()
k=['target','horizon','fold','origin'];gk=['target','horizon','family','recipe'];assert not D.duplicated(gk+['fold','origin']).any();assert set(D.set_index(k).index)==set(lab.index);assert np.max(np.abs(D.actual_pp.to_numpy()-lab.reindex(D.set_index(k).index).to_numpy()))<1e-12
assert np.isfinite(D[['actual_pp','prediction_pp']]).all().all();D['err']=D.prediction_pp-D.actual_pp;D['ae']=D.err.abs();D['sq']=D.err**2
rows=[];foldrows=[];winners=[];sensitivity=[];rng=np.random.default_rng(20261209)
for (t,h),d in D.groupby(['target','horizon'],sort=True):
 actual=lab.loc[t,h];assert len(actual)==84
 matrix=d.pivot(index=['fold','origin'],columns=['family','recipe'],values='ae').sort_index();assert matrix.shape==(84,196) and matrix.notna().all().all(),matrix.shape
 # rank every recipe on same 84 targets; no model refitting or new parameters
 agg=d.groupby(['family','recipe']).agg(n=('ae','size'),mae=('ae','mean'),rmse=('sq',lambda x:np.sqrt(x.mean())),bias=('err','mean')).sort_values(['mae','rmse'],kind='stable');assert len(agg)==196 and (agg.n==84).all()
 fold=d.groupby(['family','recipe','fold']).ae.mean().unstack();fold_rank=fold.rank(axis=0,method='min');old=agg.loc[agg.index.get_level_values(0).str.startswith(('b','m','f','t','n','p'))].index[0];new=agg.loc[agg.index.get_level_values(0).str.startswith('q')].index[0];best=agg.index[0];base=matrix[old].to_numpy();diff=matrix.to_numpy()-base[:,None]
 # Paired within-fold circular blocks, common resampling across recipes.
 # Primary length max(6,h); compare 6/12/24 and horizon-sensitive primary.
 primary=max(6,h);lookup={c:i for i,c in enumerate(matrix.columns)};winner_idx=lookup[new]
 for length in sorted({6,12,24,primary}):
  indices=[];offset=0
  for f,group in matrix.groupby(level='fold',sort=True):
   n=len(group);assert n in [24,36];starts=rng.integers(0,n,size=(10000,(n+length-1)//length));idx=((starts[:,:,None]+np.arange(length))%n).reshape(10000,-1)[:,:n]+offset;indices.append(idx);offset+=n
  idx=np.concatenate(indices,axis=1)
  if length==primary:
   boot=np.empty((10000,matrix.shape[1]))
   for i in range(0,10000,250):boot[i:i+250]=diff[idx[i:i+250]].mean(axis=1)
   lo,hi=np.quantile(boot,[.025,.975],axis=0);wl,wh=lo[winner_idx],hi[winner_idx]
  else:wl,wh=np.quantile(diff[:,winner_idx][idx].mean(axis=1),[.025,.975])
  sensitivity.append([t,h,*old,*new,length,length==primary,wl,wh])
 for rank,(key,a) in enumerate(agg.iterrows(),1):
  i=lookup[key];rows.append([t,h,*key,rank,int(a.n),a.mae,a.rmse,a.bias,fold.loc[key].max(),fold_rank.loc[key].mean(),*old,a.mae-agg.loc[old,'mae'],lo[i],hi[i],int((diff[:,i]<0).sum()),int((diff[:,i]==0).sum()),int((diff[:,i]>0).sum())]);
  for f,x in fold.loc[key].items():foldrows.append([t,h,*key,f,x,fold_rank.loc[key,f]])
 a=agg.loc[old,'mae'];b=agg.loc[new,'mae'];i=lookup[new];winners.append([t,h,*old,a,*new,b,(a-b)/a*100,lo[i],hi[i],*best,agg.loc[best,'mae'],int((diff[:,i]<0).sum()),int((diff[:,i]==0).sum()),int((diff[:,i]>0).sum())])
cols=['target','horizon','family','recipe','rank','n','mae_pp','rmse_pp','bias_pp','worst_fold_mae_pp','mean_fold_rank','baseline_family','baseline_recipe','delta_mae_pp','ci_low_pp','ci_high_pp','wins','ties','losses'];R=pd.DataFrame(rows,columns=cols);F=pd.DataFrame(foldrows,columns=['target','horizon','family','recipe','fold','mae_pp','rank']);W=pd.DataFrame(winners,columns=['target','horizon','old_family','old_recipe','old_mae','new_family','new_recipe','new_mae','improvement_pct','ci_low_pp','ci_high_pp','best_family','best_recipe','best_mae','wins','ties','losses']);assert len(R)==1960 and len(F)==5880 and len(W)==10 and len(D)==164640
S=pd.DataFrame(sensitivity,columns=['target','horizon','old_family','old_recipe','new_family','new_recipe','block_months','primary','ci_low_pp','ci_high_pp']);assert len(S)==30
for name,a in [('rankings',R),('fold-rankings',F),('winners',W),('block-sensitivity',S)]:a.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
print(W.to_string(index=False));print('PASS',len(D),len(R),len(F),len(W));print(D.groupby('family').size())
