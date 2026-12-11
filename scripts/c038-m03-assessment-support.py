import csv,sys,pathlib,hashlib,zipfile,io,collections
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def restore(name,digest,manifest):
 raw=(p/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==digest
 z=zipfile.ZipFile(io.BytesIO(raw))
 for l in z.read(manifest).decode().splitlines():
  h,n=l.split();assert hashlib.sha256(z.read(str(pathlib.PurePosixPath(manifest).parent/n))).hexdigest()==h
 return z
b=restore('b00.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f','b00/EVIDENCE.sha256')
pnl=restore('panel.zip','547c2d60d521fffe0b284d9d070c178a5e5ccf0afb4640efc054615f5acb444a','EVIDENCE.sha256')
# Read only preassessment metadata and feature columns; do not parse any actual_pp values.
rd=lambda z,n,**kw:pd.read_csv(z.open(n),**kw)
tr=rd(b,'b00/preassessment.csv',usecols=lambda c:c!='actual_pp')
a=rd(b,'b00/assessment-features.csv');assert 'actual_pp' not in a
panel=rd(pnl,'origin-features.csv').set_index('origin_et_month')
dictionary=rd(pnl,'feature-dictionary.csv')
assert len(tr)==2428 and len(a)==598 and len(panel)==322
assert (tr.target_available_et_date<='2021-01-01').all() and (tr.origin_et_month<'2021-01').all()
assert (tr.partition=='gap').sum()==148 and (a.partition=='assessment').all()
keys=['target','horizon','origin_et_month']
assert not tr.duplicated(keys).any() and not a.duplicated(keys).any()
assert set(a.origin_et_month)<=set(panel.index) and set(tr.origin_et_month)<=set(panel.index)
roster=pd.read_csv('campaigns/038-inflation-tournament/C039-point-roster.csv');assert len(roster)==219
spf=pd.read_csv('results/C036/m01/monthly-professional-features.csv').set_index('origin_et_month')
assert len(spf)==322
spfn=[s+str(h) for s in ['CPI_q','CORECPI_q'] for h in range(5)]
assert set(spfn)<=set(spf.columns)
rows=[];features=[];elig=[]
for (t,h),g in a.groupby(['target','horizon']):
 train=tr[(tr.target==t)&(tr.horizon==h)];nt=len(train);nd=len(g)
 assert nt=={1:251,3:249,6:246,12:240,24:228}[h] and nd=={1:68,3:66,6:63,12:57,24:45}[h]
 other=a[(a.target!=t)&(a.horizon==h)].set_index('origin_et_month')
 joint=int((g.lag2.notna().to_numpy() & other.reindex(g.origin_et_month).lag2.notna().to_numpy()).sum())
 surveys=spf.loc[g.origin_et_month,spfn].notna().any(axis=1)
 rows.append([t,h,nt,nd,int(g.lag2.notna().sum()),joint,int(surveys.sum()),int((train.partition=='gap').sum())])
 for name in ['lag'+str(i) for i in range(2,38)]:
  features.append([t,h,name,int(train[name].notna().sum()),int(g[name].notna().sum())])
 for name in panel.columns:
  features.append([t,h,name,int(panel.loc[train.origin_et_month,name].notna().sum()),int(panel.loc[g.origin_et_month,name].notna().sum())])
 for r in roster[(roster.target==t)&(roster.horizon==h)].itertuples(index=False):
  status='candidate_pending_model_gate'
  if r.family=='q01' and int(surveys.sum())<nd:status='unavailable_full_assessment_SPF_archive'
  elig.append([t,h,r.family,r.recipe,nt,nd,status])
assert len(rows)==10 and len(elig)==219
pd.DataFrame(rows,columns=['target','horizon','mature_train','assessment_keys','lag2_available','joint_lag2_available','SPF_any_available','mature_gap']).to_csv(out/'task-support.csv',index=False)
pd.DataFrame(features,columns=['target','horizon','feature','train_finite','assessment_finite']).to_csv(out/'feature-support.csv',index=False)
pd.DataFrame(elig,columns=['target','horizon','family','recipe','mature_train','assessment_keys','status']).to_csv(out/'candidate-support.csv',index=False)
print('PASS',len(tr),len(a),len(elig),len(features),'zero outcomes parsed, zero new fits')
