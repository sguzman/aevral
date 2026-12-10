//! Small full-batch tanh MLP with deterministic initialization and Adam.
#[derive(Clone,Debug)]pub struct Mlp{pub p:usize,pub h:usize,pub w:Vec<f64>,pub mean:f64,pub scale:f64}
#[derive(Clone,Debug)]pub struct Epoch{pub mse:f64,pub objective:f64,pub grad_norm:f64}
fn next(s:&mut u64)->u64{*s=s.wrapping_add(0x9e3779b97f4a7c15);let mut z=*s;z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
impl Mlp{
 pub fn new(p:usize,h:usize,seed:u64,mean:f64,scale:f64)->Self{
  assert!(p>0&&h>0&&mean.is_finite()&&scale.is_finite()&&scale>0.);
  let mut s=seed;let mut sample=|a:f64|((next(&mut s)>>11)as f64/(1u64<<53)as f64*2.-1.)*a;
  let mut w=(0..p*h).map(|_|sample((6./(p+h)as f64).sqrt())).collect::<Vec<_>>();
  w.extend(vec![0.;h]);w.extend((0..h).map(|_|sample((6./(h+1)as f64).sqrt())));w.push(0.);Self{p,h,w,mean,scale}
 }
 fn forward(&self,x:&[f64],a:&mut[f64])->f64{
  let k=self.p*self.h;for j in 0..self.h{a[j]=(self.w[k+j]+self.w[j*self.p..(j+1)*self.p].iter().zip(x).map(|(w,v)|w*v).sum::<f64>()).tanh();}
  self.w[k+2*self.h]+a.iter().zip(&self.w[k+self.h..k+2*self.h]).map(|(v,w)|v*w).sum::<f64>()
 }
 pub fn predict(&self,x:&[f64])->f64{assert_eq!(x.len(),self.p);self.mean+self.scale*self.forward(x,&mut vec![0.;self.h])}
 fn loss_grad(&self,x:&[Vec<f64>],y:&[f64])->Result<(Epoch,Vec<f64>),String>{
  let k=self.p*self.h;let o=k+self.h;let n=x.len()as f64;let mut g=vec![0.;self.w.len()];let mut a=vec![0.;self.h];let mut mse=0.;
  for (r,t) in x.iter().zip(y){let e=self.forward(r,&mut a)-t;mse+=e*e;g[o+self.h]+=e;
   for j in 0..self.h{g[o+j]+=e*a[j];let d=e*self.w[o+j]*(1.-a[j]*a[j]);g[k+j]+=d;for i in 0..self.p{g[j*self.p+i]+=d*r[i];}}
  }
  mse/=n;let mut penalty=0.;for i in 0..g.len(){g[i]/=n;if i<k||(i>=o&&i<o+self.h){penalty+=self.w[i]*self.w[i];g[i]+=0.01*self.w[i];}}
  let objective=0.5*mse+0.005*penalty;let norm=g.iter().map(|v|v*v).sum::<f64>().sqrt();
  if !mse.is_finite()||!objective.is_finite()||!norm.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite loss or gradient".into());}
  Ok((Epoch{mse,objective,grad_norm:norm},g))
 }
 pub fn fit(x:&[Vec<f64>],y:&[f64],h:usize,seed:u64)->Result<(Self,Vec<Epoch>),String>{
  if x.is_empty()||x.len()!=y.len()||h==0||x[0].is_empty()||x.iter().any(|r|r.len()!=x[0].len()||r.iter().any(|v|!v.is_finite()))||y.iter().any(|v|!v.is_finite()){return Err("invalid MLP input".into());}
  let n=y.len()as f64;let mean=y.iter().sum::<f64>()/n;let scale=(y.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n).sqrt();
  if !scale.is_finite()||scale<=1e-12{return Err("constant target".into());}
  let y=y.iter().map(|v|(v-mean)/scale).collect::<Vec<_>>();let mut model=Self::new(x[0].len(),h,seed,mean,scale);
  let mut m=vec![0.;model.w.len()];let mut v=m.clone();let(mut b1,mut b2)=(1.,1.);let mut history=vec![];
  for _ in 0..64{let(e,g)=model.loss_grad(x,&y)?;let clip=if e.grad_norm>5.{5./e.grad_norm}else{1.};history.push(e);b1*=0.9;b2*=0.999;
   for i in 0..model.w.len(){let d=g[i]*clip;m[i]=0.9*m[i]+0.1*d;v[i]=0.999*v[i]+0.001*d*d;model.w[i]-=0.01*(m[i]/(1.-b1))/((v[i]/(1.-b2)).sqrt()+1e-8);}
   if model.w.iter().any(|v|!v.is_finite()){return Err("nonfinite parameters".into());}
  }
  history.push(model.loss_grad(x,&y)?.0);Ok((model,history))
 }
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn gradient_central_difference(){let x=vec![vec![-1.,0.4],vec![0.5,1.],vec![0.2,-0.1]];let y=vec![0.1,-0.2,1.];let mut m=Mlp::new(2,3,42,0.,1.);let(_,g)=m.loss_grad(&x,&y).unwrap();for(i,v)in g.iter().enumerate(){let old=m.w[i];m.w[i]=old+1e-6;let a=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old-1e-6;let b=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old;assert!(((a-b)/2e-6-v).abs()<1e-7);}}
 #[test]fn fixed_training(){let x=(0..40).map(|i|vec![(i as f64-20.)/20.]).collect::<Vec<_>>();let y=x.iter().map(|v|2.*v[0]+1.).collect::<Vec<_>>();let(a,h)=Mlp::fit(&x,&y,4,42).unwrap();let(b,_)=Mlp::fit(&x,&y,4,42).unwrap();assert_eq!(a.w,b.w);assert_eq!(a.w.len(),13);assert_eq!(h.len(),65);assert!(h[64].objective<h[0].objective);assert!(a.predict(&[0.5]).is_finite());}
 #[test]fn seed_and_shape(){let a=Mlp::new(12,16,42,0.,1.);let b=Mlp::new(12,16,137,0.,1.);assert_eq!(a.w.len(),225);assert_ne!(a.w,b.w);}
 #[test]fn reject_constant_target(){assert!(Mlp::fit(&vec![vec![1.];24],&vec![2.;24],4,42).is_err());}
}
