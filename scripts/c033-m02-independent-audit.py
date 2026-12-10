import pathlib,zipfile,hashlib,io,sys,math
from collections import Counter,defaultdict
import numpy as np,pandas as pd
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data');z={}
for k,name,sha in [('panel','input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),('labels','input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),('model','c033-m02.zip','d21b70bbcfbb6b9eff688494c682038065e81a0da0214cb06dad26dbfb60689a')]:
 b=(p/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha;z[k]=zipfile.ZipFile(io.BytesIO(b))
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split();assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month');lab=rd('labels','b00/preassessment.csv');dictionary=rd('panel','feature-dictionary.csv').set_index('feature');assert len(lab)==2428 and (lab.target_available_et_date<='2021-01-01').all()
F,W,P,E,D,M,H,T,S,L,A=[rd('model',n+'.csv') for n in ['fits','weights','preprocessing','eligibility','development-predictions','development-metrics','history','tokens','windows','loadings','lag-scaling']];assert len(F)==240 and (F.status=='passed').all() and len(D)==6720 and len(M)==320 and len(E)==150
counts=Counter();err=defaultdict(float)
def check(k,a,b,tol=1e-8):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[k]=max(err[k],v);assert v<=tol,(k,v)
base=lab[lab.horizon==1].set_index(['target','origin_et_month']);assert len(base)==502
for r in lab.itertuples():check('lag_mapping',r.lag2,base.loc[(r.target,r.origin_et_month),'lag2'],1e-10)
for (t,m),r in base.iterrows():
 old=(t,str(pd.Period(m,'M')-2))
 if old in base.index:
  assert base.loc[old,'target_available_et_date']<=m+'-01';check('release_mapping',r.lag2,base.loc[old,'actual_pp'],1e-10);counts['release_mapping']+=1
prov=rd('panel','source-origin-provenance.csv');u=prov[prov.status=='usable'];assert len(prov)==30912 and len(u)==24793 and (u.available_et_date<=u.origin_et_month+'-01').all() and (u.latest_reference_month<u.origin_et_month).all()
keys=['target','horizon','fold','recipe'];G={k:{a:b for a,b in df.groupby(keys,sort=False)} for k,df in [('W',W),('H',H),('D',D),('F',F)]}
def init(p,g,seed):
 s=seed;mask=(1<<64)-1
 def sample(a):
  nonlocal s
  s=(s+0x9e3779b97f4a7c15)&mask;z=s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31;return ((z>>11)/2**53*2-1)*a
 return np.array([0. if i%(p+5)==p+4 else sample(math.sqrt(6/(p+8))) for i in range(g*4*(p+5))]+[sample(math.sqrt(6/5)) for _ in range(4)]+[0.])
def pack(values,ends):
 x=np.zeros((len(ends),12,values.shape[1]));mask=np.zeros((len(ends),12),bool)
 for i,e in enumerate(ends):
  q=values[max(0,e-11):e+1];x[i,-len(q):]=q;mask[i,-len(q):]=True
 return x,mask
def model(w,X,mask,kind,Y=None):
 n,steps,p=X.shape;g=3 if kind=='gru' else 4;k=g*4*(p+5);A=w[:k].reshape(g*4,p+5);head=w[k:-1];h=np.zeros((n,4));c=h.copy();frames=[]
 sigmoid=lambda a:1/(1+np.exp(-a))
 for t in range(steps):
  x=X[:,t];act=mask[:,t,None];a=(x@A[:,:p].T+A[:,p+4]).reshape(n,g,4);b=(h@A[:,p:p+4].T).reshape(n,g,4);v=a+b
  if kind=='gru':
   z,r=sigmoid(v[:,0]),sigmoid(v[:,1]);nn=np.tanh(a[:,2]+r*b[:,2]);hn=z*h+(1-z)*nn;cn=c;frames.append((h,c,z,r,nn,b[:,2]))
  else:
   i,f,o=sigmoid(v[:,0]),sigmoid(v[:,1]),sigmoid(v[:,2]);nn=np.tanh(v[:,3]);cn=f*c+i*nn;hn=o*np.tanh(cn);frames.append((h,c,i,f,o,nn,cn))
  h=np.where(act,hn,h);c=np.where(act,cn,c)
 pred=h@head+w[-1]
 if Y is None:return pred
 e=pred-Y;dh=e[:,None]*head;dc=np.zeros_like(dh);grad=np.zeros_like(A);go=h.T@e
 for t in range(steps-1,-1,-1):
  act=mask[:,t,None];hp,cp,*v=frames[t];x=X[:,t];d=dh*act;cc=dc*act
  if kind=='gru':
   z,r,nn,rec=v;dn=d*(1-z)*(1-nn*nn);dz=d*(hp-nn)*z*(1-z);dr=dn*rec*r*(1-r);delta=np.stack([dz,dr,dn],1);drh=np.stack([dz,dr,dn*r],1);dhp=d*z;dcp=cc
  else:
   i,f,o,nn,cn=v;tc=np.tanh(cn);c=cc+d*o*(1-tc*tc);delta=np.stack([c*nn*i*(1-i),c*cp*f*(1-f),d*tc*o*(1-o),c*i*(1-nn*nn)],1);drh=delta;dhp=np.zeros_like(dh);dcp=c*f
  delta=delta.reshape(n,-1);drh=drh.reshape(n,-1);grad[:,:p]+=delta.T@x;grad[:,p:p+4]+=drh.T@hp;grad[:,p+4]+=delta.sum(0);dh=dhp+drh@A[:,p:p+4]+dh*(~act);dc=dcp+dc*(~act)
 grad=np.r_[grad.ravel(),go,e.sum()]/n;pen=np.ones(len(w),bool);pen[p+4:k:p+5]=False;pen[-1]=False;grad[pen]+=.01*w[pen];mse=np.mean(e*e);return mse,.5*mse+.005*np.sum(w[pen]**2),grad
for (t,h),group in lab.groupby(['target','horizon']):
 group=group.sort_values('origin_et_month').reset_index(drop=True);dates=group.origin_et_month.to_numpy();assert np.all(np.diff(pd.PeriodIndex(dates,freq='M').asi8)==1);raw=panel.loc[dates]
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=np.flatnonzero((group.origin_et_month<cut[:7])&(group.target_available_et_date<=cut)&(group.partition!='gap'));dev=np.flatnonzero((group.partition=='development')&(group.development_fold==f));n=len(tr);assert n==nb-h and len(dev)==nd
  sub=lambda df:df[(df.target==t)&(df.horizon==h)&(df.fold==f)]
  y=group.actual_pp.to_numpy()[tr];yd=group.actual_pp.to_numpy()[dev];mu=y.mean();sd=y.std();Y=(y-mu)/sd;lag=group.lag2.to_numpy();lm=lag[tr].mean();ls=lag[tr].std();a=sub(A).iloc[0];check('lag_mean',a['mean'],lm);check('lag_scale',a.scale,ls)
  pp=sub(P);pp=pp[(pp.block=='quarterly')&(pp.status=='kept')].sort_values('feature');kept=list(pp.feature);assert all(dictionary.loc[x,'observation_frequency']=='Q' for x in kept)
  r=raw[kept].to_numpy();means=np.nanmean(r[tr],axis=0);scales=np.sqrt(np.nansum((r[tr]-means)**2,axis=0)/n);check('feature_mean',pp['mean'],means);check('feature_scale',pp.scale,scales);Z=np.nan_to_num((r-means)/scales);X=Z[tr];ev,u=np.linalg.eigh(X@X.T/n);ev=ev[::-1][:3];u=u[:,::-1][:,:3];ll=X.T@u/np.sqrt(n*ev);ll*=np.sign(ll[np.argmax(abs(ll),axis=0),np.arange(3)]);l=sub(L);q=l.pivot(index='feature',columns='component',values='loading').reindex(kept).to_numpy();check('loadings',q,ll);check('eigenvalues',l.groupby('component').eigenvalue.first(),ev);counts['loadings']+=len(l)
  for block in ['cpi','factor']:
   values=((lag-lm)/ls)[:,None];missing=np.zeros(len(lag),int)
   if block=='factor':values=np.column_stack([values,Z@ll/np.sqrt(ev)]);missing=np.isnan(r).sum(1)
   b=sub(T);b=b[b.block==block].sort_values('origin');assert list(b.origin)==list(dates[:dev[-1]+1]);check('tokens',b[['lag2']+(['factor1','factor2','factor3'] if block=='factor' else [])],values[:dev[-1]+1]);assert np.array_equal(b.missing_features,missing[:dev[-1]+1]);counts['tokens']+=len(b)
   a=sub(S);a=a[a.block==block];X,mask=pack(values,tr);V,vmask=pack(values,dev);miss=[]
   for ids,part in [(tr,'train'),(dev,'development')]:
    ss=a[a.partition==part].sort_values('origin');assert list(ss.origin)==list(dates[ids]);starts=np.maximum(0,ids-11);assert list(ss.start)==list(dates[starts]) and np.array_equal(ss.length,ids-starts+1);mm=[missing[s:e+1].sum() for s,e in zip(starts,ids)];assert np.array_equal(ss.missing_features,mm);counts['windows']+=len(ss)
    if part=='development':miss=mm
   for kind in ['gru','lstm']:
    for seed in [42,137]:
     recipe=f'{block}_{kind}_h4_s{seed}';key=(t,h,f,recipe);fit=G['F'][key].iloc[0];pdim=values.shape[1];w=init(pdim,3 if kind=='gru' else 4,seed);assert (fit.n_train,fit.sequence_dim,fit.parameters,fit.seed,fit.epochs,fit.train_tokens,fit.dev_tokens)==(n,pdim,len(w),seed,64,int(mask.sum()),int(vmask.sum()));check('target_mean',fit.target_mean,mu);check('target_scale',fit.target_scale,sd)
     hist=G['H'][key].sort_values('epoch');assert list(hist.epoch)==list(range(65));m=np.zeros_like(w);v=m.copy();b1=b2=1.
     for epoch,row in enumerate(hist.itertuples()):
      mse,obj,grad=model(w,X,mask,kind,Y);norm=np.linalg.norm(grad);check('mse',row.mse,mse);check('objective',row.objective,obj);check('grad_norm',row.grad_norm,norm);counts['epochs']+=1
      if epoch==0:check('initial_objective',fit.initial_objective,obj)
      if epoch==64:check('final_objective',fit.final_objective,obj);break
      grad*=min(1,5/norm) if norm else 1;b1*=.9;b2*=.999;m=.9*m+.1*grad;v=.999*v+.001*grad*grad;w-=.01*(m/(1-b1))/(np.sqrt(v/(1-b2))+1e-8)
     ww=G['W'][key].sort_values('index');assert list(ww['index'])==list(range(len(w)));check('weights',ww.value,w);counts['weights']+=len(w);q=G['D'][key].sort_values('origin');assert list(q.origin)==list(dates[dev]) and np.array_equal(q.missing_features,miss);check('actual',q.actual_pp,yd,0);check('prediction',q.prediction_pp,mu+sd*model(w,V,vmask,kind));counts['fits']+=1;counts['predictions']+=len(q)
 print(t,h,dict(counts),flush=True)
for m in M.itertuples(index=False):
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(q)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'release_mapping':498,'loadings':len(L),'tokens':len(T),'windows':len(S),'epochs':len(H),'weights':len(W),'fits':len(F),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('parameter_range',F.parameters.min(),F.parameters.max(),'ratio_range',(F.parameters/F.n_train).min(),(F.parameters/F.n_train).max());print('objective_decreased',sum(F.final_objective<F.initial_objective));print('PASS')
