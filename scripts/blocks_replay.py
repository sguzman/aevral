import math
import numpy as np

def init(p,kind,seed):
 s=seed;mask=(1<<64)-1
 def sample(a):
  nonlocal s
  s=(s+0x9e3779b97f4a7c15)&mask;z=s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31;return ((z>>11)/2**53*2-1)*a
 def weights(n,fan):return [sample(math.sqrt(6/fan)) for _ in range(n)]
 d=12*p
 if kind=='blocks':w=weights(4*d,d+4)+[0.]*4+weights(d*4,d+4)+[0.]*d+weights(4,5)+[0.]+weights(16*p,4*p+4)+[0.]*4
 elif kind=='ssm':w=weights(4*p,p+4)+[0.]*8
 else:w=weights(4*p,p+4)+[0.]*4+weights(48,13)+weights(16,8)+[0.]*4
 return np.array(w+weights(4,5)+[0.])

def model(w,X,mask,kind,Y=None):
 n,steps,p=X.shape;head=w[-5:-1];pen=np.ones(len(w),bool);pen[-1]=False
 if kind=='blocks':
  d=12*p;a=4*d;b=a+4;c=b+4*d;e0=c+d;a2=e0+5;b2=a2+16*p
  pen[a:b]=False;pen[c:e0]=False;pen[e0+4]=False;pen[b2:b2+4]=False
  z=X[:,::-1].reshape(n,d);mm=mask[:,::-1];A=w[:a].reshape(4,d);B=w[b:c].reshape(d,4);C=w[a2:b2].reshape(4,4*p)
  h=np.tanh(z@A.T+w[a:b]);res=(z-h@B.T-w[c:e0]).reshape(n,12,p)*mm[:,:,None]
  count=np.maximum(mm.reshape(n,4,3).sum(2),1);pool=(res.reshape(n,4,3,p).sum(2)/count[:,:,None]).reshape(n,4*p)
  u=np.tanh(pool@C.T+w[b2:b2+4]);pred=h@w[e0:e0+4]+w[e0+4]+u@head+w[-1]
  if Y is None:return pred
  e=pred-Y;du=e[:,None]*head*(1-u*u);dp=(du@C).reshape(n,4,p)/count[:,:,None];db=-(np.repeat(dp,3,axis=1)*mm[:,:,None]).reshape(n,d);dh=(e[:,None]*w[e0:e0+4]+db@B)*(1-h*h)
  grad=np.r_[(dh.T@z).ravel(),dh.sum(0),(db.T@h).ravel(),db.sum(0),h.T@e,e.sum(),(du.T@pool).ravel(),du.sum(0),u.T@e,e.sum()]/n
 elif kind=='ssm':
  a=4*p;b=a+4;pen[a:b]=False;sig=1/(1+np.exp(-w[b:b+4]));alpha=.99*sig;A=w[:a].reshape(4,p);inj=X@A.T+w[a:b];states=[np.zeros((n,4))]
  for t in range(steps):states.append(np.where(mask[:,t,None],alpha*states[-1]+(1-alpha)*inj[:,t],states[-1]))
  h=np.tanh(states[-1]);pred=h@head+w[-1]
  if Y is None:return pred
  e=pred-Y;dh=e[:,None]*head*(1-h*h);ga=np.zeros_like(A);gb=np.zeros(4);gl=np.zeros(4)
  for t in reversed(range(steps)):
   active=mask[:,t,None];d=dh*active*(1-alpha);ga+=d.T@X[:,t];gb+=d.sum(0);gl+=(dh*active*(states[t]-inj[:,t])).sum(0)*.99*sig*(1-sig);dh=np.where(active,dh*alpha,dh)
  grad=np.r_[ga.ravel(),gb,gl,h.T@e,e.sum()]/n
 else:
  a=4*p;b=a+4;f=b+48;c=f+16;pen[a:b]=False;pen[c:c+4]=False;A=w[:a].reshape(4,p);B=w[b:f].reshape(12,4)[::-1];C=w[f:c].reshape(4,4)
  h=np.tanh(X@A.T+w[a:b]);m=mask[:,:,None]/mask.sum(1)[:,None,None];r=h[:,-1]+(h*B*m).sum(1);u=np.tanh(r@C.T+w[c:c+4]);out=r+u;pred=out@head+w[-1]
  if Y is None:return pred
  e=pred-Y;d=e[:,None]*head;df=d*(1-u*u);dr=d+df@C;dh=dr[:,None]*B*m;dh[:,-1]+=dr;dh*=1-h*h;gb=(dr[:,None]*h*m).sum(0)[::-1]
  grad=np.r_[(dh.reshape(-1,4).T@X.reshape(-1,p)).ravel(),dh.sum((0,1)),gb.ravel(),(df.T@r).ravel(),df.sum(0),out.T@e,e.sum()]/n
 grad[pen]+=.01*w[pen];mse=np.mean(e*e);return mse,.5*mse+.005*np.sum(w[pen]**2),grad
