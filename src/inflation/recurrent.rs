//! Compact GRU/LSTM with explicit full-window BPTT and fixed full-batch Adam.
#[derive(Clone,Copy,Debug)]pub enum Kind{Gru,Lstm}
impl Kind{fn gates(self)->usize{match self{Self::Gru=>3,Self::Lstm=>4}}}
#[derive(Clone)]struct Frame{h:Vec<f64>,c:Vec<f64>,g:Vec<Vec<f64>>,rec:Vec<f64>}
impl Frame{fn zero(h:usize)->Self{Self{h:vec![0.;h],c:vec![0.;h],g:vec![vec![0.;h];4],rec:vec![0.;h]}}}
#[derive(Clone)]pub struct Model{pub kind:Kind,pub p:usize,pub h:usize,pub w:Vec<f64>,pub mean:f64,pub scale:f64}
pub struct Epoch{pub mse:f64,pub objective:f64,pub grad_norm:f64}
fn next(s:&mut u64)->u64{*s=s.wrapping_add(0x9e3779b97f4a7c15);let mut z=*s;z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
fn sig(v:f64)->f64{1./(1.+(-v).exp())}
impl Model{
 pub fn new(kind:Kind,p:usize,h:usize,seed:u64,mean:f64,scale:f64)->Self{
  assert!(p>0&&h>0);let stride=p+h+1;let mut s=seed;let mut sample=|a:f64|((next(&mut s)>>11) as f64/(1u64<<53) as f64*2.-1.)*a;
  let mut w=(0..kind.gates()*h*stride).map(|i|if i%stride==stride-1{0.}else{sample((6./(p+2*h)as f64).sqrt())}).collect::<Vec<_>>();
  w.extend((0..h).map(|_|sample((6./(h+1)as f64).sqrt())));w.push(0.);Self{kind,p,h,w,mean,scale}
 }
 fn head(&self)->usize{self.kind.gates()*self.h*(self.p+self.h+1)}
 fn at(&self,g:usize,j:usize)->usize{(g*self.h+j)*(self.p+self.h+1)}
 fn affine(&self,g:usize,j:usize,x:&[f64],h:&[f64])->(f64,f64){
  let a=self.at(g,j);let v=self.w[a+self.p+self.h]+self.w[a..a+self.p].iter().zip(x).map(|(w,v)|w*v).sum::<f64>();
  let r=self.w[a+self.p..a+self.p+self.h].iter().zip(h).map(|(w,v)|w*v).sum::<f64>();(v,r)
 }
 fn forward(&self,x:&[Vec<f64>])->(Vec<Frame>,f64){
  let mut frames=vec![Frame::zero(self.h)];
  for row in x{let p=frames.last().unwrap();let mut f=Frame::zero(self.h);for j in 0..self.h{
   match self.kind{
    Kind::Gru=>{for g in 0..2{let(a,b)=self.affine(g,j,row,&p.h);f.g[g][j]=sig(a+b);}
     let(a,b)=self.affine(2,j,row,&p.h);f.rec[j]=b;let(z,r)=(f.g[0][j],f.g[1][j]);let n=(a+r*b).tanh();f.g[2][j]=n;f.h[j]=z*p.h[j]+(1.-z)*n;}
    Kind::Lstm=>{for g in 0..4{let(a,b)=self.affine(g,j,row,&p.h);f.g[g][j]=if g==3{(a+b).tanh()}else{sig(a+b)};}
     let(i,q,o,n)=(f.g[0][j],f.g[1][j],f.g[2][j],f.g[3][j]);f.c[j]=q*p.c[j]+i*n;f.h[j]=o*f.c[j].tanh();}
   }
  }frames.push(f);}
  let a=self.head();let y=self.w[a+self.h]+self.w[a..a+self.h].iter().zip(&frames.last().unwrap().h).map(|(w,h)|w*h).sum::<f64>();(frames,y)
 }
 pub fn predict(&self,x:&[Vec<f64>])->f64{self.mean+self.scale*self.forward(x).1}
 fn sample_grad(&self,x:&[Vec<f64>],target:f64,g:&mut[f64])->f64{
  let(frames,y)=self.forward(x);let e=y-target;let a=self.head();let mut dh=vec![0.;self.h];let mut dc=dh.clone();
  g[a+self.h]+=e;for j in 0..self.h{g[a+j]+=e*frames.last().unwrap().h[j];dh[j]=e*self.w[a+j];}
  for t in (0..x.len()).rev(){let p=&frames[t];let f=&frames[t+1];let row=&x[t];let mut prev=vec![0.;self.h];let mut pc=prev.clone();
   for j in 0..self.h{let mut d=[0.;4];let rec;
    match self.kind{
     Kind::Gru=>{let(z,r,n)=(f.g[0][j],f.g[1][j],f.g[2][j]);prev[j]+=dh[j]*z;d[0]=dh[j]*(p.h[j]-n)*z*(1.-z);d[2]=dh[j]*(1.-z)*(1.-n*n);d[1]=d[2]*f.rec[j]*r*(1.-r);rec=[d[0],d[1],d[2]*r,0.];}
     Kind::Lstm=>{let(i,q,o,n)=(f.g[0][j],f.g[1][j],f.g[2][j],f.g[3][j]);let tc=f.c[j].tanh();let c=dc[j]+dh[j]*o*(1.-tc*tc);d=[c*n*i*(1.-i),c*p.c[j]*q*(1.-q),dh[j]*tc*o*(1.-o),c*i*(1.-n*n)];rec=d;pc[j]=c*q;}
    }
    for gate in 0..self.kind.gates(){let k=self.at(gate,j);for i in 0..self.p{g[k+i]+=d[gate]*row[i];}
     for i in 0..self.h{g[k+self.p+i]+=rec[gate]*p.h[i];prev[i]+=rec[gate]*self.w[k+self.p+i];}
     g[k+self.p+self.h]+=d[gate];}
   }dh=prev;dc=pc;
  }e*e
 }
 fn loss_grad(&self,x:&[Vec<Vec<f64>>],y:&[f64])->Result<(Epoch,Vec<f64>),String>{
  let n=y.len()as f64;let mut g=vec![0.;self.w.len()];let mut mse=0.;
  for (r,t) in x.iter().zip(y){mse+=self.sample_grad(r,*t,&mut g);}mse/=n;
  let a=self.head();let stride=self.p+self.h+1;let mut pen=0.;for i in 0..g.len(){g[i]/=n;if (i<a&&i%stride!=stride-1)||(i>=a&&i<a+self.h){pen+=self.w[i]*self.w[i];g[i]+=0.01*self.w[i];}}
  let objective=0.5*mse+0.005*pen;let norm=g.iter().map(|v|v*v).sum::<f64>().sqrt();
  if !objective.is_finite()||!norm.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite loss/gradient".into());}Ok((Epoch{mse,objective,grad_norm:norm},g))
 }
 pub fn fit(kind:Kind,x:&[Vec<Vec<f64>>],y:&[f64],h:usize,seed:u64)->Result<(Self,Vec<Epoch>),String>{
  if x.is_empty()||x.len()!=y.len()||h==0||x[0].is_empty()||x[0][0].is_empty(){return Err("invalid sequence shape".into());}
  let p=x[0][0].len();if x.iter().any(|r|r.is_empty()||r.len()>12||r.iter().any(|v|v.len()!=p||v.iter().any(|q|!q.is_finite())))||y.iter().any(|v|!v.is_finite()){return Err("invalid sequence input".into());}
  let n=y.len()as f64;let mean=y.iter().sum::<f64>()/n;let scale=(y.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n).sqrt();if !scale.is_finite()||scale<=1e-12{return Err("constant target".into());}
  let y=y.iter().map(|v|(v-mean)/scale).collect::<Vec<_>>();let mut model=Self::new(kind,p,h,seed,mean,scale);let mut m=vec![0.;model.w.len()];let mut v=m.clone();let(mut b1,mut b2)=(1.,1.);let mut history=vec![];
  for _ in 0..64{let(e,g)=model.loss_grad(x,&y)?;let clip=if e.grad_norm>5.{5./e.grad_norm}else{1.};history.push(e);b1*=0.9;b2*=0.999;
   for i in 0..model.w.len(){let d=g[i]*clip;m[i]=0.9*m[i]+0.1*d;v[i]=0.999*v[i]+0.001*d*d;model.w[i]-=0.01*(m[i]/(1.-b1))/((v[i]/(1.-b2)).sqrt()+1e-8);}
   if model.w.iter().any(|v|!v.is_finite()){return Err("nonfinite parameters".into());}
  }history.push(model.loss_grad(x,&y)?.0);Ok((model,history))
 }
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn all_parameters_gradient(){let x=vec![vec![vec![0.2,-0.3],vec![0.7,0.1]],vec![vec![0.5,0.2]]];let y=vec![0.3,-0.1];for kind in [Kind::Gru,Kind::Lstm]{let mut m=Model::new(kind,2,4,42,0.,1.);let(_,g)=m.loss_grad(&x,&y).unwrap();for(i,v)in g.iter().enumerate(){let old=m.w[i];m.w[i]=old+1e-6;let a=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old-1e-6;let b=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old;assert!(((a-b)/2e-6-v).abs()<1e-7,"{kind:?} {i}");}}}
 #[test]fn variable_lengths_and_shapes(){for kind in [Kind::Gru,Kind::Lstm]{let a=Model::new(kind,1,4,42,0.,1.);assert_eq!(a.w.len(),kind.gates()*4*6+5);assert!(a.predict(&[vec![1.]]).is_finite());assert!(a.predict(&vec![vec![1.];12]).is_finite());}}
 #[test]fn fixed_training(){let x=(0..30).map(|i|vec![vec![i as f64/30.];3]).collect::<Vec<_>>();let y=(0..30).map(|i|i as f64/15.).collect::<Vec<_>>();for kind in [Kind::Gru,Kind::Lstm]{let(a,h)=Model::fit(kind,&x,&y,4,42).unwrap();let(b,_)=Model::fit(kind,&x,&y,4,42).unwrap();assert_eq!(a.w,b.w);assert_eq!(h.len(),65);assert!(h[64].objective<h[0].objective);}}
}
