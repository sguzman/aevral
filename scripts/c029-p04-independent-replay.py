"""Independent P04 audit. Pass the directory containing the seven named ZIP files.
Requires pandas and NumPy; only archived vintage inputs and outcome-free panel read.
"""
import zipfile, hashlib, pathlib, pandas as pd, numpy as np, json, sys
from functools import lru_cache
P=pathlib.Path(sys.argv[1])
S=[('existing-cpi','9dd1365406e937799e39b40a5197e276eda0806dee3516ca54419203a4a45a81'),('existing-macro','b42f3dcdbe3ae6c7e00d41791a58b2d065d2f9972a2b47119a88f67846e0d243'),('monthly-normalized','c7e52784271e40f55e0a2f943ae07b60f65eed70a57b4875644e85e90ca488f0'),('quarterly-normalized','534a855ebd97846f15dc799f787f48c628bae8192c8bac73f8e064b3f94109eb'),('diverse-normalized','e424217ae57b57f88c3f02ebeefda53d295066fb41322f05e77d2869bf54f5ac'),('recovery-normalized','34dd7556b52d87b82b59ae778ffd402dc451fca0ca5a2589bee14ecc0a0c0597')]
def check(name,digest):
 p=P/f'c029-{name}.zip';assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
 z=zipfile.ZipFile(p)
 for l in z.read('EVIDENCE.sha256').decode().splitlines():
  h,n=l.split(maxsplit=1);n=n.strip().lstrip('*')
  if name=='existing-cpi' and n not in ['vintage-panel.csv','vintage-coverage.csv']:continue
  with z.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,(name,n)
 return z
def read(z,n,**kw):return pd.read_csv(z.open(n),**kw)
Z=check('panel','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6')
F=read(Z,'origin-features.csv').set_index('origin_et_month');D=read(Z,'feature-dictionary.csv');V=read(Z,'source-origin-provenance.csv').set_index(['series','origin_et_month']);C=read(Z,'cohort-feature-index.csv');assert hashlib.sha256(Z.read('cohort-feature-index.csv')).hexdigest()=='338d44fbf80e95a82b81e31588130eb6356e853f60e30b100471c0ba95fe6111'
assert F.shape==(322,868) and len(V)==30912 and V.index.is_unique and len(C)==3118
out=pd.DataFrame(index=F.index,columns=F.columns,dtype=float)
@lru_cache(None)
def month(s):return int(s[:4])*12+int(s[5:7])-1
orig=np.array([month(o) for o in F.index]);rate={'RUC','LFPART','CUT','CUM','RATESAV'};signed={'RINVCHI','RNX','RENTI','NPSAV','TRANPF','NBRBASA','NBRECBASA','YNGSUB','YNDPAID','YNUCPRFW','YNOSG','YNSD'}
count=0;verified=0
for name,h in S:
 z=check(name,h);cpi=name=='existing-cpi';cv=read(z,'vintage-coverage.csv'); df=read(z,'vintage-panel.csv' if cpi else 'macro-vintage-panel.csv',dtype={'reference_month':str}); count+=len(df)
 if cpi: cv=cv.rename(columns={'vintage_month':'vintage_label'});cv['available_et_date']=(pd.PeriodIndex(cv.vintage_label,freq='M')+1).astype(str)+'-01';df=df.rename(columns={'vintage_month':'vintage_label','index_level':'level'})
 for s,sub in df.groupby('series',sort=False):
  cvv=cv[cv.series==s].sort_values('available_et_date');meta=D[D.series==s].iloc[0];of=meta.observation_frequency;vf=meta.vintage_frequency;step=1 if of=='M' else 3
  p=sub.pivot(index='reference_month',columns='vintage_label',values='level');assert p.count().to_dict()==dict(zip(cvv[cvv.nonmissing_levels>0].vintage_label,cvv[cvv.nonmissing_levels>0].nonmissing_levels)),s
  p.index=[month(t) for t in p.index];ages=np.array([month(x) for x in cvv.available_et_date]);ix=np.searchsorted(ages,orig,side='right')-1
  for k,o in enumerate(F.index):
   r=V.loc[(s,o)];j=ix[k];o_i=orig[k];v='' if j<0 else cvv.iloc[j].vintage_label;available=None if j<0 else ages[j];vage=None if j<0 else o_i-available
   assert ('' if pd.isna(r.vintage_label) else r.vintage_label)==v
   assert (None if pd.isna(r.vintage_age_months) else r.vintage_age_months)==vage
   x=p[v].dropna() if v in p else pd.Series(dtype=float);t=int(x.index[-1]) if len(x) else None
   age=None if t is None else o_i-t
   status='no_vintage' if j<0 else 'stale_vintage' if vage>(0 if vf=='M' else 2) else 'empty_vintage' if t is None else 'stale_reference' if age>(6 if of=='M' else 9) else 'usable'
   assert status==r.status,(s,o,status,r.status)
   assert (None if pd.isna(r.reference_age_months) else r.reference_age_months)==age
   assert (None if pd.isna(r.latest_reference_month) else month(r.latest_reference_month))==t
   assert (None if pd.isna(r.available_et_date) else month(r.available_et_date))==available
   assert r.observation_frequency==of and r.vintage_frequency==vf
   if t is not None:assert t<o_i and (of!='Q' or (t+1)%3==0)
   verified+=1
   if status!='usable':continue
   def change(t,d):
    a=x.get(t,np.nan);b=x.get(t-d,np.nan)
    if s=='M1' and (t-d<month('2020-05')<=t or (t>=month('2019-01') and t-d<=month('2019-12'))):return np.nan
    if s in rate or s in signed:return a-b
    return 100*(a/b-1) if a>0 and b>0 else np.nan
   ch=[change(t-i*step,12 if s=='POP' else step) for i in range(4)]
   fields={f'chg_lag{i}':z for i,z in enumerate(ch)}
   if s!='POP':fields['chg_12m']=change(t,12)
   fields.update(mean3=np.mean(ch[:3]),sd3=np.std(ch[:3]),reference_age_months=age,vintage_age_months=vage)
   if s in rate:fields['rate_level']=x[t]
   for field,val in fields.items():out.at[o,f'{s}__{field}']=val
 print(name,len(df),'verified',flush=True)
assert count==9639173 and verified==30912
A=out.to_numpy();B=F.to_numpy();assert np.array_equal(np.isnan(A),np.isnan(B));delta=np.nanmax(abs(A-B));assert np.allclose(A,B,rtol=1e-12,atol=1e-10,equal_nan=True)
part=C.groupby('origin_et_month').partition.first();coverage=read(Z,'feature-coverage.csv')
for p in ['train','development','gap','assessment','ALL']:
 actual=out.loc[part[part==p].index] if p!='ALL' else out
 expected=coverage[coverage.partition==p].set_index('feature').nonmissing
 assert actual.count().equals(expected.reindex(actual.columns).astype('int64'))
print(json.dumps({'cells':count,'provenance_rows':verified,'features':int(A.size),'finite':int(np.isfinite(A).sum()),'missing':int(np.isnan(A).sum()),'max_abs_error':float(delta),'coverage_records':len(coverage),'cohort_hash_match':True,'outcomes_read':False,'pass':True}))
