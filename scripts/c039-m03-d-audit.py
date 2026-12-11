"""C039 independent batch D reconstruction, never reads assessment labels."""
import numpy as np,pandas as pd,pathlib,sys,collections,math
from functools import reduce
p=pathlib.Path(sys.argv[1]);rd=lambda k,n:pd.read_csv(p/k/n,float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month')
lab=rd('b00','preassessment.csv');ev=rd('b00','assessment-features.csv')
assert len(lab)==2428 and len(ev)==598 and 'actual_pp' not in ev and (lab.target_available_et_date<='2021-01-01').all()
F,P,E,D,S,W,H,T,L,A,WIN,U=[rd('batch',n+'.csv') for n in ['fits','preprocessing','eligibility','assessment-predictions','support','weights','history','tokens','loadings','lag-scaling','windows','unavailable']]
assert len(F)==len(E)==20 and (F.status=='passed').all() and len(D)==872
dictionary=rd('panel','feature-dictionary.csv')
base_names=list(dictionary[~dictionary.series.isin(['PCPI','PCPIX','PPPI','PPPIX'])].feature)
ppi_names=list(dictionary[dictionary.series.isin(['PPPI','PPPIX'])].feature)
assert len(base_names)==850 and len(ppi_names)==10
monthly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='M')].feature)
quarterly=list(dictionary[(dictionary.feature.isin(base_names))&(dictionary.observation_frequency=='Q')].feature)
cpi=['lag'+str(i) for i in range(2,14)]
blocks={'cpi':cpi,'monthly':monthly,'quarterly':quarterly,'macro':base_names,'combined':cpi+base_names,'cpi_ppi':cpi+ppi_names,'expanded':cpi+base_names+ppi_names}
counts=collections.Counter();err=collections.defaultdict(float)
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
def check(name,a,b,tol=1e-10):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[name]=max(err[name],v);assert v<=tol,(name,v)
def sub(df,t,h,f,r):return df[(df.target==t)&(df.horizon==h)&(df.family==f)&(df.recipe==r)]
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

from temporal_replay import init as temporal_init,model as temporal_model
from blocks_replay import init as blocks_init,model as blocks_model
for fit in F.itertuples(index=False):
 t,h,f,r=fit.target,fit.horizon,fit.family,fit.recipe;cut='2021-01-01';assert fit.cutoff==cut
 tr=lab[(lab.target==t)&(lab.horizon==h)].sort_values('origin_et_month')
 dev=ev[(ev.target==t)&(ev.horizon==h)].sort_values('origin_et_month')
 aug,kind,_,seed=r.split('_');seed=int(seed[1:]);assert seed in [42,137];names=blocks['quarterly' if aug=='factor' else 'cpi']
 union=pd.concat([lab[lab.target==t],ev[ev.target==t]],ignore_index=True)
 for _,g in union.groupby('origin_et_month'):
  assert g.lag2.isna().all() or g.lag2.notna().all()
  if g.lag2.notna().all():check('cross_horizon_lag',g.lag2.to_numpy(),np.full(len(g),g.lag2.iloc[0]),1e-10)
 base=union.drop_duplicates('origin_et_month').set_index('origin_et_month').sort_index()
 first=pd.Period(base.index[0],freq='M')
 def dates(o):return [str(v) for v in pd.period_range(max(first,pd.Period(o,'M')-11),pd.Period(o,'M'),freq='M')]
 def supported(o):return all(d in base.index and pd.notna(base.loc[d,'lag2']) for d in dates(o))
 assert all(supported(o) for o in tr.origin_et_month)
 miss=dev[~dev.origin_et_month.map(supported)];un=sub(U,t,h,f,r)
 assert set(un.origin)==set(miss.origin_et_month) and len(un)==len(miss);counts['unavailable']+=len(un)
 dev=dev[dev.origin_et_month.map(supported)]
 n=len(tr);y=tr.actual_pp.to_numpy();assert n==fit.n_train
 pp=sub(P,t,h,f,r).sort_values('feature');assert list(pp.feature)==sorted(names)
 s=sub(S,t,h,f,r);assert list(s[s.role=='train'].origin)==list(tr.origin_et_month) and list(s[s.role=='eval'].origin)==list(dev.origin_et_month)
 assert list(s[s.role=='train'].available)==list(tr.target_available_et_date) and list(s[s.role=='eval'].available)==list(dev.target_available_et_date)
 counts['support']+=len(s)
 xx=pd.concat([tr[cpi],panel.loc[tr.origin_et_month].set_axis(tr.index)],axis=1)
 vv=pd.concat([dev[cpi],panel.loc[dev.origin_et_month].set_axis(dev.index)],axis=1)
 seen=set();kept=[];means=[];scales=[]
 for row in pp.itertuples(index=False):
  a=xx[row.feature].to_numpy();v=a[np.isfinite(a)];k=len(v);assert k==row.finite
  if k<24 or 4*k<n:decision='coverage'
  else:
   m=seq(v)/k;sd=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n)
   if sd<=1e-12:decision='constant'
   else:
    key=tuple(None if np.isnan(q) else float(q) for q in a);decision='duplicate' if key in seen else 'kept';seen.add(key)
  assert row.status==decision,(t,h,f,r,row.feature,row.status,decision);counts['preprocessing']+=1
  if decision=='kept':check('mean',row.mean,m);check('scale',row.scale,sd);kept.append(row.feature);means.append(m);scales.append(sd)
 ee=sub(E,t,h,f,r).iloc[0];assert (ee.n_train,ee.n_eval,ee.candidate,ee.kept)==(n,len(dev),len(names),len(kept))
 counts['eligibility']+=1
 X=np.nan_to_num((xx[kept].to_numpy()-means)/scales);V=np.nan_to_num((vv[kept].to_numpy()-means)/scales);nameidx={v:i for i,v in enumerate(kept)};pdim=len(kept)
 pred=sub(D,t,h,f,r).sort_values('origin_et_month');assert list(pred.origin_et_month)==list(dev.origin_et_month)
 lag=tr.lag2.to_numpy();lm=lag.mean();ls=lag.std();a=sub(A,t,h,f,r).iloc[0];check('lag_mean',a['mean'],lm);check('lag_scale',a.scale,ls)
 b=base.loc[:dev.origin_et_month.iloc[-1]];b=b[b.lag2.notna()];values=((b.lag2.to_numpy()-lm)/ls)[:,None]
 if aug=='factor':
  eigen,vec=np.linalg.eigh(X@X.T/n);eigen=eigen[::-1][:3];vec=vec[:,::-1][:,:3];ll=X.T@vec/np.sqrt(n*eigen);ll*=np.sign(ll[np.argmax(abs(ll),axis=0),np.arange(3)])
  l=sub(L,t,h,f,r);check('loadings',l.pivot(index='feature',columns='component',values='loading').reindex(kept).to_numpy(),ll,1e-8);check('eigenvalues',l.groupby('component').eigenvalue.first(),eigen,1e-8);counts['loadings']+=len(l)
  z=np.nan_to_num((panel.loc[b.index,kept].to_numpy()-means)/scales);values=np.column_stack([values,z@ll/np.sqrt(eigen)])
 else:assert sub(L,t,h,f,r).empty
 tok=sub(T,t,h,f,r).sort_values('origin');assert list(tok.origin)==list(b.index);check('tokens',tok[['lag2']+(['factor1','factor2','factor3'] if aug=='factor' else [])],values,1e-8);counts['tokens']+=len(tok)
 by=dict(zip(b.index,values))
 def pack_exact(group,role):
  xx=np.zeros((len(group),12,values.shape[1]));mask=np.zeros((len(group),12),bool)
  ww=sub(WIN,t,h,f,r);ww=ww[ww.role==role].sort_values('origin');assert list(ww.origin)==list(group.origin_et_month)
  for i,(o,row) in enumerate(zip(group.origin_et_month,ww.itertuples(index=False))):
   ds=dates(o);assert row.start==ds[0] and row.length==len(ds);xx[i,-len(ds):]=np.array([by[d] for d in ds]);mask[i,-len(ds):]=True
  counts['windows']+=len(ww);return xx,mask
 xt,mask=pack_exact(tr,'train');xv,vmask=pack_exact(dev,'eval');mu=y.mean();sd=y.std();Y=(y-mu)/sd;pdim=values.shape[1]
 if f=='n02':w=init(pdim,3 if kind=='gru' else 4,seed);mod=model
 elif f=='n03':w=temporal_init(pdim,kind,seed);mod=temporal_model
 else:assert f=='n04';w=blocks_init(pdim,kind,seed);mod=blocks_model
 assert (fit.parameters,fit.seed,fit.epochs,fit.n_features)==(len(w),seed,64,pdim)
 check('target_mean',fit.target_mean,mu);check('target_scale',fit.target_scale,sd)
 hist=sub(H,t,h,f,r).sort_values('epoch');assert list(hist.epoch)==list(range(65));m=np.zeros_like(w);v=m.copy();b1=b2=1.
 for epoch,row in enumerate(hist.itertuples()):
  mse,obj,grad=mod(w,xt,mask,kind,Y);norm=np.linalg.norm(grad);check('mse',row.mse,mse,1e-8);check('objective',row.objective,obj,1e-8);check('grad_norm',row.grad_norm,norm,1e-8);counts['epochs']+=1
  if epoch==0:check('initial_objective',fit.initial_objective,obj)
  if epoch==64:check('final_objective',fit.final_objective,obj);break
  grad*=min(1,5/norm) if norm else 1;b1*=.9;b2*=.999;m=.9*m+.1*grad;v=.999*v+.001*grad*grad;w-=.01*(m/(1-b1))/(np.sqrt(v/(1-b2))+1e-8)
 ww=sub(W,t,h,f,r).sort_values('index');assert list(ww['index'])==list(range(len(w)));check('weights',ww.value,w,1e-8);counts['weights']+=len(w);check('prediction',pred.prediction_pp,mu+sd*mod(w,xv,vmask,kind),1e-8);counts['fits']+=1;counts['predictions']+=len(pred)
assert counts['fits']==20 and counts['predictions']==872 and counts['unavailable']==324 and counts['preprocessing']==len(P) and counts['support']==len(S) and counts['eligibility']==len(E) and counts['loadings']==len(L) and counts['tokens']==len(T) and counts['windows']==len(WIN) and counts['epochs']==len(H) and counts['weights']==len(W)
print(dict(counts));print(dict(err));print('PASS')
