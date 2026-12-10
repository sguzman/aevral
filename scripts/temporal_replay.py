import math
import numpy as np

def init(p,kind,seed):
 s=seed;mask=(1<<64)-1
 def sample(a):
  nonlocal s
  s=(s+0x9e3779b97f4a7c15)&mask;z=s;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask;z^=z>>31;return ((z>>11)/2**53*2-1)*a
 def weights(n,fan):return [sample(math.sqrt(6/fan)) for _ in range(n)]
 w=weights(12*p,3*(p+4))+[0.]*4+weights(48,24)+[0.]*4 if kind=='tcn' else weights(4*p,p+4)+[0.]*4+weights(48,8)+[0.]*12+weights(16,8)+[0.]*4
 return np.array(w+weights(4,5)+[0.])

def model(w,X,mask,kind,Y=None):
 n,steps,p=X.shape;head=w[-5:-1];pen=np.ones(len(w),bool);pen[-9:-5]=False;pen[-1]=False
 if kind=='tcn':
  a=12*p;b=a+4;c=b+48;K=w[:a].reshape(3,4,p);J=w[b:c].reshape(3,4,4);pen[a:b]=False
  h=np.broadcast_to(w[a:b],(n,steps,4)).copy()
  for l in range(3):h[:,l:]+=X[:,:steps-l]@K[l].T
  h=np.tanh(h)*mask[:,:,None];r=h[:,-1].copy()+w[c:c+4]
  for l in range(3):r+=h[:,steps-1-2*l]@J[l].T
  out=np.tanh(r);pred=out@head+w[-1]
  if Y is None:return pred
  e=pred-Y;d=e[:,None]*head*(1-out*out);dh=np.zeros_like(h);dh[:,-1]=d;gj=[]
  for l in range(3):
   j=steps-1-2*l;gj.append(d.T@h[:,j]);dh[:,j]+=d@J[l]
  dh*=mask[:,:,None]*(1-h*h);gk=[]
  for l in range(3):gk.append(dh[:,l:].reshape(-1,4).T@X[:,:steps-l].reshape(-1,p))
  grad=np.r_[np.ravel(gk),dh.sum((0,1)),np.ravel(gj),d.sum(0),out.T@e,e.sum()]/n
 else:
  a=4*p;q=a+4;k=q+16;v=k+16;pos=v+16;f=pos+12;b=f+16;pen[a:q]=False
  emb=w[:a].reshape(4,p);Q=w[q:k].reshape(4,4);K=w[k:v].reshape(4,4);V=w[v:pos].reshape(4,4);F=w[f:b].reshape(4,4)
  h=np.tanh(X@emb.T+w[a:q]);query=h[:,-1]@Q.T;keys=h@K.T;values=h@V.T
  logits=np.sum(query[:,None]*keys,axis=2)/2+w[pos:f][::-1];logits=np.where(mask,logits,-np.inf);probs=np.exp(logits-logits.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
  r=h[:,-1]+np.sum(probs[:,:,None]*values,axis=1);u=np.tanh(r@F.T+w[b:b+4]);out=r+u;pred=out@head+w[-1]
  if Y is None:return pred
  e=pred-Y;d=e[:,None]*head;df=d*(1-u*u);dr=d+df@F;dp=np.sum(values*dr[:,None],axis=2);dl=probs*(dp-np.sum(probs*dp,axis=1,keepdims=True));dq=np.sum(dl[:,:,None]*keys,axis=1)/2;dk=dl[:,:,None]*query[:,None]/2;dv=probs[:,:,None]*dr[:,None];dh=dk@K+dv@V;dh[:,-1]+=dr+dq@Q;dh*=1-h*h
  flat=h.reshape(-1,4);grad=np.r_[(dh.reshape(-1,4).T@X.reshape(-1,p)).ravel(),dh.sum((0,1)),(dq.T@h[:,-1]).ravel(),(dk.reshape(-1,4).T@flat).ravel(),(dv.reshape(-1,4).T@flat).ravel(),dl.sum(0)[::-1],(df.T@r).ravel(),df.sum(0),out.T@e,e.sum()]/n
 grad[pen]+=.01*w[pen];mse=np.mean(e*e);return mse,.5*mse+.005*np.sum(w[pen]**2),grad
