import numpy as np,pandas as pd,zipfile,hashlib,pathlib,collections,math,sys
from functools import reduce
seq=lambda v:reduce(lambda a,b:a+float(b),v,0.)
p=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/data')
files={'panel':('input-16335291356.zip','60a7cd77962dc682560d3869a575eb9f4b310b0d5dc0733f59d545f8ca6c3bf6'),'labels':('input-16316426979.zip','947a118b1177d546a46fa8cc0d129f200f1f40d302a0562d598e7a79bf904b8f'),'mlp':('c033-m01.zip','24d08e57326bf24fa44d638dd0708ac7e8cf490777987302ec1f6e243274f7ac')}
z={}
for k,(name,sha) in files.items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha;z[k]=zipfile.ZipFile(p/name)
 for m in z[k].namelist():
  if m.endswith('EVIDENCE.sha256'):
   for line in z[k].read(m).decode().splitlines():
    h,n=line.split();assert hashlib.sha256(z[k].read(str(pathlib.PurePosixPath(m).parent/n))).hexdigest()==h
rd=lambda k,n:pd.read_csv(z[k].open(n),float_precision='round_trip')
panel=rd('panel','origin-features.csv').set_index('origin_et_month');lab=rd('labels','b00/preassessment.csv');assert len(lab)==2428 and lab.partition.isin(['train','development','gap']).all() and (lab.target_available_et_date<='2021-01-01').all()
F,W,P,E,D,M,H=[rd('mlp',n+'.csv') for n in ['fits','weights','preprocessing','eligibility','development-predictions','development-metrics','history']];assert len(F)==240 and (F.status=='passed').all() and len(D)==6720 and len(M)==320 and len(E)==150
counts=collections.Counter();err=collections.defaultdict(float);keys=['target','horizon','fold','recipe'];G={k:{a:b.sort_values({'W':'index','H':'epoch','D':'origin','F':'recipe'}[k]) for a,b in df.groupby(keys,sort=False)} for k,df in [('W',W),('H',H),('D',D),('F',F)]}
def check(k,a,b,tol=1e-8):
 v=float(np.max(np.abs(np.asarray(a)-np.asarray(b))));err[k]=max(err[k],v);assert v<=tol,(k,v)
def init(p,h,seed):
 s=seed;mask=(1<<64)-1
 def sample(a):
  nonlocal s
  s=(s+0x9e3779b97f4a7c15)&mask;z=s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31;return ((z>>11)/2**53*2-1)*a
 return np.array([sample(math.sqrt(6/(p+h))) for _ in range(p*h)]+[0.]*h+[sample(math.sqrt(6/(h+1))) for _ in range(h)]+[0.])
for (t,h),g in lab.groupby(['target','horizon']):
 g=g.sort_values('origin_et_month');xx=pd.concat([g[['lag'+str(i) for i in range(2,14)]],panel.loc[g.origin_et_month].set_axis(g.index)],axis=1)
 for f,cut,nb,nd in [('D1','2012-01-01',144,36),('D2','2015-01-01',180,24),('D3','2017-01-01',204,24)]:
  tr=(g.origin_et_month<cut[:7])&(g.target_available_et_date<=cut)&(g.partition!='gap');dev=(g.partition=='development')&(g.development_fold==f);n=int(sum(tr));assert n==nb-h and sum(dev)==nd
  y=g.loc[tr,'actual_pp'].to_numpy();yd=g.loc[dev,'actual_pp'].to_numpy();mu=y.mean();sd=y.std();Y=(y-mu)/sd
  for block in ['cpi','combined']:
   pp=P[(P.target==t)&(P.horizon==h)&(P.fold==f)&(P.block==block)&(P.status=='kept')].sort_values('feature');kept=list(pp.feature);means=[];scales=[]
   for name in kept:
    v=xx.loc[tr,name].dropna().to_numpy();m=seq(v)/len(v);s=math.sqrt(seq((float(q)-m)*(float(q)-m) for q in v)/n);means.append(m);scales.append(s)
   check('feature_mean',pp['mean'],means);check('feature_scale',pp.scale,scales);X=np.nan_to_num((xx.loc[tr,kept].to_numpy()-means)/scales);V=(xx.loc[dev,kept].to_numpy()-means)/scales;miss=np.isnan(V).sum(1);V=np.nan_to_num(V);pdim=len(kept)
   for width in [4,16]:
    for seed in [42,137]:
     r=f'{block}_mlp_h{width}_s{seed}';key=(t,h,f,r);fit=G['F'][key].iloc[0];k=pdim*width;o=k+width;size=k+2*width+1;assert (fit.n_train,fit.n_features,fit.cutoff,fit.width,fit.seed,fit.parameters,fit.epochs)==(n,pdim,cut,width,seed,size,64);check('target_mean',fit.target_mean,mu);check('target_scale',fit.target_scale,sd)
     w=init(pdim,width,seed);m=np.zeros(size);v=m.copy();b1=b2=1.;pen=np.ones(size,dtype=bool);pen[k:o]=False;pen[-1]=False;hist=G['H'][key];assert list(hist.epoch)==list(range(65))
     for epoch in range(65):
      a=np.tanh(X@w[:k].reshape(width,pdim).T+w[k:o]);pred=a@w[o:-1]+w[-1];e=pred-Y;mse=(e*e).mean();obj=.5*mse+.005*np.sum(w[pen]**2);delta=e[:,None]*w[o:-1]*(1-a*a);grad=np.r_[(delta.T@X/n).ravel(),delta.mean(0),a.T@e/n,e.mean()];grad[pen]+=.01*w[pen];norm=np.linalg.norm(grad);row=hist.iloc[epoch];check('mse',row.mse,mse);check('objective',row.objective,obj);check('gradient_norm',row.grad_norm,norm);counts['epochs']+=1
      if epoch==0:check('initial_objective',fit.initial_objective,obj)
      if epoch==64:check('final_objective',fit.final_objective,obj);break
      d=grad*min(1,5/norm) if norm>0 else grad;b1*=.9;b2*=.999;m=.9*m+.1*d;v=.999*v+.001*d*d;w-=.01*(m/(1-b1))/(np.sqrt(v/(1-b2))+1e-8)
     ww=G['W'][key];assert list(ww['index'])==list(range(size));check('weights',ww.value,w);counts['weights']+=size;pred=mu+sd*(np.tanh(V@w[:k].reshape(width,pdim).T+w[k:o])@w[o:-1]+w[-1]);q=G['D'][key];assert list(q.origin)==list(g.loc[dev,'origin_et_month']) and np.array_equal(q.missing_features,miss);check('actual',q.actual_pp,yd,0);check('prediction',q.prediction_pp,pred);counts['fits']+=1;counts['predictions']+=len(q)
 print(t,h,dict(counts),flush=True)
for m in M.itertuples(index=False):
 q=D[(D.target==m.target)&(D.horizon==m.horizon)&(D.recipe==m.recipe)];q=q if m.fold=='ALL' else q[q.fold==m.fold];e=q.prediction_pp-q.actual_pp;assert len(e)==m.n and q.missing_features.sum()==m.missing_features;check('metrics',[abs(e).mean(),np.sqrt((e*e).mean()),e.mean()],[m.mae_pp,m.rmse_pp,m.bias_pp]);counts['metrics']+=1
assert counts=={'epochs':len(H),'weights':len(W),'fits':len(F),'predictions':len(D),'metrics':len(M)}
print(dict(counts));print(dict(err));print('parameter_range',F.parameters.min(),F.parameters.max(),'ratio_range',(F.parameters/F.n_train).min(),(F.parameters/F.n_train).max());print('objective_decreased',sum(F.final_objective<F.initial_objective));print('PASS')
