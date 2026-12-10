//! Compact residual forecast blocks, stable diagonal SSM, and temporal/channel mixer.
const H:usize=4;
type V=[f64;H];
#[derive(Clone,Copy,Debug)]pub enum Kind{Blocks,Ssm,Mixer}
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
   Kind::Blocks=>{let d=12*p;weights(&mut w,H*d,d+H);w.extend([0.;H]);weights(&mut w,d*H,d+H);w.extend(vec![0.;d]);weights(&mut w,H,H+1);w.push(0.);weights(&mut w,H*4*p,4*p+H);w.extend([0.;H]);}
   Kind::Ssm=>{weights(&mut w,H*p,p+H);w.extend([0.;H]);w.extend([0.;H]);}
   Kind::Mixer=>{weights(&mut w,H*p,p+H);w.extend([0.;H]);weights(&mut w,12*H,13);weights(&mut w,H*H,2*H);w.extend([0.;H]);}
  }
  weights(&mut w,H,H+1);w.push(0.);Self{kind,p,w,mean,scale}
 }
 fn pen(&self,i:usize)->bool{
  let p=self.p;let end=self.w.len()-1;if i==end{return false;}
  match self.kind{
   Kind::Blocks=>{let d=12*p;let a=H*d;let b=a+H+d*H;let c=b+d+H;!(a..a+H).contains(&i)&&!(b..b+d).contains(&i)&&i!=c&&!(end-2*H..end-H).contains(&i)}
   Kind::Ssm=>!(H*p..H*p+H).contains(&i),
   Kind::Mixer=>!(H*p..H*p+H).contains(&i)&&!(end-2*H..end-H).contains(&i)
  }
 }
 fn head(&self,h:&V)->f64{let a=self.w.len()-H-1;self.w[a+H]+dot(&self.w[a..a+H],h)}
 fn head_grad(&self,h:&V,e:f64,g:&mut[f64])->V{let a=self.w.len()-H-1;for j in 0..H{g[a+j]+=e*h[j];}g[a+H]+=e;std::array::from_fn(|j|e*self.w[a+j])}
 fn blocks(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{
  let p=self.p;let n=x.len();let d=12*p;let a=H*d;let b=a+H;let c=b+d*H;let e0=c+d;let a2=e0+H+1;let b2=a2+H*4*p;
  let mut z=vec![0.;d];for (l,row) in x.iter().rev().enumerate(){z[l*p..(l+1)*p].copy_from_slice(row);}
  let mut h1=mat(&self.w[..a],&z);for j in 0..H{h1[j]+=self.w[a+j];}let h1=tanh(h1);
  let mut residual=vec![0.;d];for i in 0..n*p{residual[i]=z[i]-self.w[c+i]-dot(&self.w[b+i*H..b+(i+1)*H],&h1);}
  let mut pool=vec![0.;4*p];let mut count=[0usize;4];for l in 0..n{count[l/3]+=1;for j in 0..p{pool[(l/3)*p+j]+=residual[l*p+j];}}
  for k in 0..4{if count[k]>0{for j in 0..p{pool[k*p+j]/=count[k]as f64;}}}
  let mut h2=mat(&self.w[a2..b2],&pool);for j in 0..H{h2[j]+=self.w[b2+j];}let h2=tanh(h2);
  let y=dot(&self.w[e0..e0+H],&h1)+self.w[e0+H]+self.head(&h2);
  let Some(target)=target else{return y;};let e=y-target;
  let d2=tanh_grad(&h2,&self.head_grad(&h2,e,g));let mut dp=vec![0.;4*p];backward(&self.w[a2..b2],&pool,&d2,&mut g[a2..b2],&mut dp);bias(&mut g[b2..b2+H],&d2);
  let mut dh1:V=std::array::from_fn(|j|e*self.w[e0+j]);for j in 0..H{g[e0+j]+=e*h1[j];}g[e0+H]+=e;
  for i in 0..n*p{let l=i/p;let delta=-dp[(l/3)*p+i%p]/count[l/3]as f64;g[c+i]+=delta;for j in 0..H{g[b+i*H+j]+=delta*h1[j];dh1[j]+=delta*self.w[b+i*H+j];}}
  let d1=tanh_grad(&h1,&dh1);let mut dz=vec![0.;d];backward(&self.w[..a],&z,&d1,&mut g[..a],&mut dz);bias(&mut g[a..b],&d1);e*e
 }
 fn ssm(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{
  let p=self.p;let a=H*p;let b=a+H;let sig:V=std::array::from_fn(|j|1./(1.+(-self.w[b+j]).exp()));let alpha=sig.map(|v|0.99*v);
  let mut states=vec![[0.;H]];let mut inj=vec![];
  for row in x{let mut z=mat(&self.w[..a],row);for j in 0..H{z[j]+=self.w[a+j];}let prev=states.last().unwrap();states.push(std::array::from_fn(|j|alpha[j]*prev[j]+(1.-alpha[j])*z[j]));inj.push(z);}
  let h=tanh(*states.last().unwrap());let y=self.head(&h);let Some(target)=target else{return y;};let e=y-target;let mut dh=tanh_grad(&h,&self.head_grad(&h,e,g));
  let mut dx=vec![0.;p];for t in (0..x.len()).rev(){let d:V=std::array::from_fn(|j|dh[j]*(1.-alpha[j]));for j in 0..H{g[b+j]+=dh[j]*(states[t][j]-inj[t][j])*0.99*sig[j]*(1.-sig[j]);}dx.fill(0.);backward(&self.w[..a],&x[t],&d,&mut g[..a],&mut dx);bias(&mut g[a..b],&d);for j in 0..H{dh[j]*=alpha[j];}}e*e
 }
 fn mixer(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{
  let p=self.p;let n=x.len();let a=H*p;let b=a+H;let f=b+12*H;let c=f+H*H;let h=x.iter().map(|row|{let mut z=mat(&self.w[..a],row);for j in 0..H{z[j]+=self.w[a+j];}tanh(z)}).collect::<Vec<_>>();
  let mut r=h[n-1];for t in 0..n{for j in 0..H{r[j]+=self.w[b+(n-1-t)*H+j]*h[t][j]/n as f64;}}
  let mut u=mat(&self.w[f..c],&r);for j in 0..H{u[j]+=self.w[c+j];}let u=tanh(u);let out=std::array::from_fn(|j|r[j]+u[j]);let y=self.head(&out);let Some(target)=target else{return y;};let e=y-target;let d=self.head_grad(&out,e,g);let df=tanh_grad(&u,&d);let mut dr=d;backward(&self.w[f..c],&r,&df,&mut g[f..c],&mut dr);bias(&mut g[c..c+H],&df);
  let mut dx=vec![0.;p];for t in 0..n{let k=b+(n-1-t)*H;let mut dh=[0.;H];for j in 0..H{g[k+j]+=dr[j]*h[t][j]/n as f64;dh[j]=dr[j]*self.w[k+j]/n as f64+if t==n-1{dr[j]}else{0.};}let d=tanh_grad(&h[t],&dh);dx.fill(0.);backward(&self.w[..a],&x[t],&d,&mut g[..a],&mut dx);bias(&mut g[a..b],&d);}e*e
 }
 fn sample(&self,x:&[Vec<f64>],target:Option<f64>,g:&mut[f64])->f64{match self.kind{Kind::Blocks=>self.blocks(x,target,g),Kind::Ssm=>self.ssm(x,target,g),Kind::Mixer=>self.mixer(x,target,g)}}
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
 #[test]fn all_parameters_gradient(){for kind in [Kind::Blocks,Kind::Ssm,Kind::Mixer]{for p in [1,4]{let x=vec![(0..12).map(|t|(0..p).map(|j|((t+2*j)as f64*0.4).sin()).collect()).collect(),vec![vec![0.5;p]]];let y=vec![0.3,-0.1];let mut m=Model::new(kind,p,42,0.,1.);let(_,g)=m.loss_grad(&x,&y).unwrap();for(i,v)in g.iter().enumerate(){let old=m.w[i];m.w[i]=old+1e-6;let a=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old-1e-6;let b=m.loss_grad(&x,&y).unwrap().0.objective;m.w[i]=old;assert!(((a-b)/2e-6-v).abs()<1e-7,"{kind:?} {p} {i}");}}}}
 #[test]fn shape_and_shortened(){for kind in [Kind::Blocks,Kind::Ssm,Kind::Mixer]{for p in [1,4]{let m=Model::new(kind,p,42,0.,1.);assert_eq!(m.w.len(),match kind{Kind::Blocks=>124*p+18,Kind::Ssm=>4*p+13,Kind::Mixer=>4*p+77});assert!(m.predict(&[vec![0.2;p]]).is_finite());assert!(m.predict(&vec![vec![0.2;p];12]).is_finite());}}}
 #[test]fn fixed_training(){let x=(0..30).map(|i|vec![vec![i as f64/30.];6]).collect::<Vec<_>>();let y=(0..30).map(|i|i as f64/15.).collect::<Vec<_>>();for kind in [Kind::Blocks,Kind::Ssm,Kind::Mixer]{let(a,h)=Model::fit(kind,&x,&y,4,42).unwrap();let(b,_)=Model::fit(kind,&x,&y,4,42).unwrap();assert_eq!(a.w,b.w);assert_eq!(h.len(),65);assert!(h[64].objective<h[0].objective);}}
 #[test]fn causal_prefix(){let m=Model::new(Kind::Mixer,1,137,0.,1.);let mut x=vec![vec![0.2],vec![0.5]];let p=m.predict(&x);x.push(vec![100.]);assert_eq!(m.predict(&x[..2]),p);}
 #[test]fn stable_diagonal_transition(){let mut m=Model::new(Kind::Ssm,1,42,0.,1.);m.w.fill(0.);m.w[0]=1.;m.w[12]=1.;let x=vec![vec![1.];12];let expected=(1.-0.495_f64.powi(12)).tanh();assert!((m.predict(&x)-expected).abs()<1e-12);for v in [-100.,100.]{m.w[8]=v;assert!(m.predict(&x).is_finite());}}

}
