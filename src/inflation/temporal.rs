//! Compact causal temporal convolution and single-query residual attention.
const H:usize=4;
type V=[f64;H];
#[derive(Clone,Copy,Debug)]pub enum Kind{Tcn,Attention}
#[derive(Clone)]pub struct Model{pub kind:Kind,pub p:usize,pub w:Vec<f64>,pub mean:f64,pub scale:f64}
pub struct Epoch{pub mse:f64,pub objective:f64,pub grad_norm:f64}
fn next(s:&mut u64)->u64{*s=s.wrapping_add(0x9e3779b97f4a7c15);let mut z=*s;z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn mat(w:&[f64],x:&[f64])->V{std::array::from_fn(|j|dot(&w[j*x.len()..(j+1)*x.len()],x))}
fn add(a:&mut V,b:&V){for j in 0..H{a[j]+=b[j];}}
fn backward(w:&[f64],x:&[f64],d:&V,g:&mut[f64],dx:&mut[f64]){
 for j in 0..H{for i in 0..x.len(){let k=j*x.len()+i;g[k]+=d[j]*x[i];dx[i]+=d[j]*w[k];}}
}
fn tanh(a:V)->V{a.map(f64::tanh)}
fn tanh_grad(a:&V,d:&V)->V{std::array::from_fn(|j|d[j]*(1.-a[j]*a[j]))}
fn bias(g:&mut[f64],d:&V){for j in 0..H{g[j]+=d[j];}}
impl Model{
 pub fn new(kind:Kind,p:usize,seed:u64,mean:f64,scale:f64)->Self{
  assert!([1,4].contains(&p));let mut s=seed;let mut w=vec![];
  let mut weights=|w:&mut Vec<f64>,n:usize,fan:usize|{let a=(6./fan as f64).sqrt();for _ in 0..n{w.push(((next(&mut s)>>11)as f64/(1u64<<53)as f64*2.-1.)*a);}};
  match kind{
   Kind::Tcn=>{weights(&mut w,3*H*p,3*(p+H));w.extend([0.;H]);weights(&mut w,3*H*H,6*H);w.extend([0.;H]);}
   Kind::Attention=>{weights(&mut w,H*p,p+H);w.extend([0.;H]);weights(&mut w,3*H*H,2*H);w.extend([0.;12]);weights(&mut w,H*H,2*H);w.extend([0.;H]);}
  }
  weights(&mut w,H,H+1);w.push(0.);Self{kind,p,w,mean,scale}
 }
 fn pen(&self,i:usize)->bool{
  let p=self.p;let end=self.w.len()-1;if i==end{return false;}
  match self.kind{Kind::Tcn=>!(3*H*p..3*H*p+H).contains(&i)&&!(end-2*H..end-H).contains(&i),
   Kind::Attention=>!(H*p..H*p+H).contains(&i)&&!(end-2*H..end-H).contains(&i)}
 }
 fn head(&self,h:&V)->f64{let a=self.w.len()-H-1;self.w[a+H]+dot(&self.w[a..a+H],h)}
 fn head_grad(&self,h:&V,e:f64,g:&mut[f64])->V{let a=self.w.len()-H-1;for j in 0..H{g[a+j]+=e*h[j];}g[a+H]+=e;std::array::from_fn(|j|e*self.w[a+j])}
 fn tcn(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{
  let p=self.p;let n=x.len();let a=3*H*p;let b=a+H;let c=b+3*H*H;let mut h=vec![];
  for t in 0..n{let mut v:V=std::array::from_fn(|j|self.w[a+j]);for l in 0..3{if t>=l{add(&mut v,&mat(&self.w[l*H*p..(l+1)*H*p],&x[t-l]));}}h.push(tanh(v));}
  let t=n-1;let mut v:V=std::array::from_fn(|j|self.w[c+j]+h[t][j]);for l in 0..3{if t>=2*l{add(&mut v,&mat(&self.w[b+l*H*H..b+(l+1)*H*H],&h[t-2*l]));}}
  let u=tanh(v);let y=self.head(&u);let Some(target)=target else{return y;};let e=y-target;let d=tanh_grad(&u,&self.head_grad(&u,e,g));let mut dh=vec![[0.;H];n];add(&mut dh[t],&d);bias(&mut g[c..c+H],&d);
  for l in 0..3{if t>=2*l{let k=b+l*H*H;backward(&self.w[k..k+H*H],&h[t-2*l],&d,&mut g[k..k+H*H],&mut dh[t-2*l]);}}
  let mut dx=vec![0.;p];for t in 0..n{let d=tanh_grad(&h[t],&dh[t]);bias(&mut g[a..a+H],&d);for l in 0..3{if t>=l{let k=l*H*p;dx.fill(0.);backward(&self.w[k..k+H*p],&x[t-l],&d,&mut g[k..k+H*p],&mut dx);}}}
  e*e
 }
 fn attention(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{
  let p=self.p;let n=x.len();let a=H*p;let q=a+H;let k=q+H*H;let v=k+H*H;let pos=v+H*H;let f=pos+12;let b=f+H*H;
  let h=x.iter().map(|row|{let mut u=mat(&self.w[..a],row);for j in 0..H{u[j]+=self.w[a+j];}tanh(u)}).collect::<Vec<_>>();
  let query=mat(&self.w[q..k],&h[n-1]);let keys=h.iter().map(|u|mat(&self.w[k..v],u)).collect::<Vec<_>>();let values=h.iter().map(|u|mat(&self.w[v..pos],u)).collect::<Vec<_>>();
  let mut probs=keys.iter().enumerate().map(|(t,key)|dot(&query,key)/2.+self.w[pos+n-1-t]).collect::<Vec<_>>();
  let m=probs.iter().copied().fold(f64::NEG_INFINITY,f64::max);for z in &mut probs{*z=(*z-m).exp();}let sum=probs.iter().sum::<f64>();for z in &mut probs{*z/=sum;}
  let mut r=h[n-1];for(t,value)in values.iter().enumerate(){for j in 0..H{r[j]+=probs[t]*value[j];}}
  let mut u=mat(&self.w[f..b],&r);for j in 0..H{u[j]+=self.w[b+j];}let u=tanh(u);let out=std::array::from_fn(|j|r[j]+u[j]);let y=self.head(&out);let Some(target)=target else{return y;};let e=y-target;
  let d=self.head_grad(&out,e,g);let df=tanh_grad(&u,&d);let mut dr=d;backward(&self.w[f..b],&r,&df,&mut g[f..b],&mut dr);bias(&mut g[b..b+H],&df);
  let mut dh=vec![[0.;H];n];add(&mut dh[n-1],&dr);let dp=values.iter().map(|u|dot(&dr,u)).collect::<Vec<_>>();let avg=dot(&probs,&dp);let mut dq=[0.;H];
  for t in 0..n{let dl=probs[t]*(dp[t]-avg);g[pos+n-1-t]+=dl;let dk=std::array::from_fn(|j|dl*query[j]/2.);let dv=std::array::from_fn(|j|probs[t]*dr[j]);
   for j in 0..H{dq[j]+=dl*keys[t][j]/2.;}
   backward(&self.w[k..v],&h[t],&dk,&mut g[k..v],&mut dh[t]);backward(&self.w[v..pos],&h[t],&dv,&mut g[v..pos],&mut dh[t]);
  }
  backward(&self.w[q..k],&h[n-1],&dq,&mut g[q..k],&mut dh[n-1]);
  let mut dx=vec![0.;p];for t in 0..n{let d=tanh_grad(&h[t],&dh[t]);bias(&mut g[a..a+H],&d);dx.fill(0.);backward(&self.w[..a],&x[t],&d,&mut g[..a],&mut dx);}e*e
 }
 fn sample(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{match self.kind{Kind::Tcn=>self.tcn(x,target,g),Kind::Attention=>self.attention(x,target,g)}}
 pub fn predict(&self,x:&[Vec<f64>])->f64{self.mean+self.scale*self.sample(x,None,&mut[])}
 fn loss_grad(&self,x:&[Vec<Vec<f64>>],y:&[f64])->Result<(Epoch,Vec<f64>),String>{
  let n=y.len()as f64;let mut g=vec![0.;self.w.len()];let mut mse=0.;
  for(r,t)in x.iter().zip(y){mse+=self.sample(r,Some(*t),&mut g);}mse/=n;let mut pen=0.;for i in 0..g.len(){g[i]/=n;if self.pen(i){pen+=self.w[i]*self.w[i];g[i]+=0.01*self.w[i];}}
  let objective=0.5*mse+0.005*pen;let norm=g.iter().map(|v|v*v).sum::<f64>().sqrt();if !objective.is_finite()||!norm.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite loss/gradient".into());}Ok((Epoch{mse,objective,grad_norm:norm},g))
 }
 pub fn fit(kind:Kind,x:&[Vec<Vec<f64>>],y:&[f64],h:usize,seed:u64)->Result<(Self,Vec<Epoch>),String>{
  if x.is_empty()||x.len()!=y.len()||h!=H||x[0].is_empty()||x[0][0].is_empty(){return Err("invalid sequence shape".into());}
  let p=x[0][0].len();if ![1,4].contains(&p)||x.iter().any(|r|r.is_empty()||r.len()>12||r.iter().any(|v|v.len()!=p||v.iter().any(|q|!q.is_finite())))||y.iter().any(|v|!v.is_finite()){return Err("invalid sequence input".into());}
  let n=y.len()as f64;let mean=y.iter().sum::<f64>()/n;let scale=(y.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n).sqrt();if !scale.is_finite()||scale<=1e-12{return Err("constant target".into());}
  let y=y.iter().map(|v|(v-mean)/scale).collect::<Vec<_>>();let mut model=Self::new(kind,p,seed,mean,scale);let mut m=vec![0.;model.w.len()];let mut v=m.clone();let(mut b1,mut b2)=(1.,1.);let mut history=vec![];
  for _ in 0..64{let(e,g)=model.loss_grad(x,&y)?;let clip=if e.grad_norm>5.{5./e.grad_norm}else{1.};history.push(e);b1*=0.9;b2*=0.999;for i in 0..model.w.len(){let d=g[i]*clip;m[i]=0.9*m[i]+0.1*d;v[i]=0.999*v[i]+0.001*d*d;model.w[i]-=0.01*(m[i]/(1.-b1))/((v[i]/(1.-b2)).sqrt()+1e-8);}if model.w.iter().any(|v|!v.is_finite()){return Err("nonfinite parameters".into());}}
  history.push(model.loss_grad(x,&y)?.0);Ok((model,history))
 }
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn all_parameters_gradient(){for kind in [Kind::Tcn,Kind::Attention]{for p in [1,4]{let x=vec![(0..12).map(|t|(0..p).map(|j|((t+2*j)as f64*0.4).sin()).collect()).collect(),vec![vec![0.5;p]]];let y=vec![0.3,-0.1];let mut m=Model::new(kind,p,42,0.,1.);let(_,g)=m.loss_grad(&x,&y).unwrap();for(i,v)in g.iter().enumerate(){let old=m.w[i];m.w[i]=old+1e-6;let a=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old-1e-6;let b=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old;assert!(((a-b)/2e-6-v).abs()<1e-7,"{kind:?} {p} {i}");}}}}
 #[test]fn shape_and_shortened(){for kind in [Kind::Tcn,Kind::Attention]{for p in [1,4]{let m=Model::new(kind,p,42,0.,1.);assert_eq!(m.w.len(),match kind{Kind::Tcn=>12*p+61,Kind::Attention=>4*p+89});assert!(m.predict(&[vec![0.2;p]]).is_finite());assert!(m.predict(&vec![vec![0.2;p];12]).is_finite());}}}
 #[test]fn fixed_training(){let x=(0..30).map(|i|vec![vec![i as f64/30.];6]).collect::<Vec<_>>();let y=(0..30).map(|i|i as f64/15.).collect::<Vec<_>>();for kind in [Kind::Tcn,Kind::Attention]{let(a,h)=Model::fit(kind,&x,&y,4,42).unwrap();let(b,_)=Model::fit(kind,&x,&y,4,42).unwrap();assert_eq!(a.w,b.w);assert_eq!(h.len(),65);assert!(h[64].objective<h[0].objective);}}
 #[test]fn causal_prefix(){let m=Model::new(Kind::Attention,1,137,0.,1.);let mut x=vec![vec![0.2],vec![0.5]];let p=m.predict(&x);x.push(vec![100.]);assert_eq!(m.predict(&x[..2]),p);}
}
