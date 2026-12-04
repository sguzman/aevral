//! Observed-only low-pass complex spectral interpolation.
use crate::{adam::Adam,c024_features::Track};
use std::sync::OnceLock;
const N:usize=72;const K:usize=12;const M:usize=16;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{FiA,FiB}
impl Recipe{
 pub fn track(self)->Track{match self{Self::FiA=>Track::A,Self::FiB=>Track::B}}
 fn channels(self)->usize{match self{Self::FiA=>1,Self::FiB=>10}}
 fn aux(self)->usize{match self{Self::FiA=>8,Self::FiB=>4}}
}
type Z=(f64,f64);
static DFT:OnceLock<[[Z;N];K]>=OnceLock::new();
static INV:OnceLock<[[Z;M];24]>=OnceLock::new();
fn dft(x:&[f64;N])->[Z;K]{
 let table=DFT.get_or_init(||std::array::from_fn(|k|std::array::from_fn(|t|{let a=std::f64::consts::TAU*(k*t)as f64/N as f64;(a.cos(),-a.sin())})));
 std::array::from_fn(|k|table[k].iter().zip(x).fold((0.,0.),|(r,i),(&(c,s),&v)|(r+c*v,i+s*v)))
}
fn inverse()->&'static [[Z;M];24]{
 INV.get_or_init(||std::array::from_fn(|t|std::array::from_fn(|k|{
 let a=std::f64::consts::TAU*(k*(t+N))as f64/96.;if k==0{(1./72.,0.)}else{(2.*a.cos()/72.,-2.*a.sin()/72.)}
 })))
}
struct Features{spec:Vec<Z>,mean:f64,sd:f64,aux:Vec<f64>}
fn features(r:Recipe,x:&[f64])->Result<Features,String>{
 if x.len()!=r.track().width()||x.iter().any(|v|!v.is_finite()){return Err("invalid FITS input".into())}
 let c=r.channels();let mut spec=Vec::with_capacity(c*K);let(mut mean,mut sd)=(0.,0.);
 for j in 0..c{
 let mut v:[f64;N]=std::array::from_fn(|t|x[t*c+j]);
 let mu=v.iter().sum::<f64>()/N as f64;
 let sigma=(v.iter().map(|z|(z-mu).powi(2)).sum::<f64>()/N as f64+1e-5).sqrt();
 if !mu.is_finite()||!sigma.is_finite(){return Err("nonfinite FITS scale".into())}
 if j==0{mean=mu;sd=sigma;}
 for z in &mut v{*z=(*z-mu)/sigma;}spec.extend(dft(&v));
 }
 Ok(Features{spec,mean,sd,aux:x[N*c..].to_vec()})
}
struct Layout{n:usize,bias:usize,aux:usize,a:usize,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let n=r.channels()*K;let bias=2*M*n;let aux=bias+2*M;let a=r.aux();let end=aux+24*(a+1);Self{n,bias,aux,a,end}}
}
#[derive(Clone)]
pub struct Fits{pub recipe:Recipe,pub weights:Vec<f64>}
impl Fits{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut state=seed.max(1);
 let mut fill=|s:&mut[f64],bound:f64|{for v in s{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*bound;}};
 fill(&mut weights[..l.bias],(3./(l.n+M)as f64).sqrt());
 fill(&mut weights[l.aux..l.aux+24*l.a],(6./(l.a+24)as f64).sqrt());Self{recipe,weights}
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn predict_features(&self,f:&Features)->Result<[f64;24],String>{
 let l=Layout::new(self.recipe);let w=&self.weights;
 if w.len()!=l.end||w.iter().any(|v|!v.is_finite()){return Err("invalid FITS weights".into())}
 let z:[Z;M]=std::array::from_fn(|k|{
 let(mut re,mut im)=(w[l.bias+2*k],w[l.bias+2*k+1]);
 for(j,&(x,y))in f.spec.iter().enumerate(){let i=2*(k*l.n+j);let(a,b)=(w[i],w[i+1]);re+=a*x-b*y;im+=a*y+b*x;}(re,im)
 });
 let inv=inverse();let point=std::array::from_fn(|t|{
 let v=(0..M).map(|k|z[k].0*inv[t][k].0+z[k].1*inv[t][k].1).sum::<f64>();
 f.mean+f.sd*v+w[l.aux+24*l.a+t]+(0..l.a).map(|j|w[l.aux+t*l.a+j]*f.aux[j]).sum::<f64>()
 });
 if point.iter().any(|v|!v.is_finite()){return Err("nonfinite FITS forecast".into())}Ok(point)
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{self.predict_features(&features(self.recipe,x)?)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let f=features(self.recipe,x)?;let p=self.predict_features(&f)?;let l=Layout::new(self.recipe);let mut g=vec![0.;l.end];let mut loss=0.;let mut dz=[(0.,0.);M];let inv=inverse();
 for t in 0..24{let e=p[t]-y[t];loss+=e*e/24.;let d=2.*e/24.;
 g[l.aux+24*l.a+t]=d;for j in 0..l.a{g[l.aux+t*l.a+j]=d*f.aux[j];}
 for k in 0..M{dz[k].0+=d*f.sd*inv[t][k].0;dz[k].1+=d*f.sd*inv[t][k].1;}
 }
 for(k,&(r,i))in dz.iter().enumerate(){g[l.bias+2*k]=r;g[l.bias+2*k+1]=i;
 for(j,&(x,y))in f.spec.iter().enumerate(){let n=2*(k*l.n+j);g[n]=r*x+i*y;g[n+1]=-r*y+i*x;}
 }
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite FITS gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
 let(loss,g)=self.gradient(x,y)?;let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !norm.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if norm>5.{5./norm}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn spectral_reference(){
 let x=std::array::from_fn(|t|3.+2.*(std::f64::consts::TAU*3.*t as f64/72.).cos()+4.*(std::f64::consts::TAU*5.*t as f64/72.).sin());
 let z=dft(&x);assert!((z[0].0-216.).abs()<1e-10);assert!((z[3].0-72.).abs()<1e-10);assert!((z[5].1+144.).abs()<1e-10);
 for(k,&(r,i))in z.iter().enumerate(){if ![0,3,5].contains(&k){assert!(r.hypot(i)<1e-10);}}
 let f=features(Recipe::FiA,&[2.;80]).unwrap();assert_eq!(f.mean,2.);assert!(f.spec.iter().all(|&z|z==(0.,0.)));
 }
 #[test]fn independent_complex_reference(){
 for r in [Recipe::FiA,Recipe::FiB]{let c=r.channels();let l=Layout::new(r);let mut x=vec![0.;r.track().width()];
 for t in 0..N{x[t*c]=3.+2.*(std::f64::consts::TAU*3.*t as f64/72.).cos();}
 let mut m=Fits{recipe:r,weights:vec![0.;l.end]};
 // Map input bin 3 to output bin 4 with multiplier 1+2i, plus DC bias.
 let i=2*(4*l.n+3);m.weights[i]=1.;m.weights[i+1]=2.;m.weights[l.bias]=72.;m.weights[l.bias+1]=99.;
 let y=m.forward(&x).unwrap();let sd=(2.00001_f64).sqrt();
 for(t,&v)in y.iter().enumerate(){let a=std::f64::consts::TAU*4.*(t+72)as f64/96.;let expected=3.+sd+2.*a.cos()-4.*a.sin();assert!((v-expected).abs()<1e-10);}
 }}
 #[test]fn gradient_and_learning(){
 for r in [Recipe::FiA,Recipe::FiB]{let mut m=Fits::new(r,42);let l=Layout::new(r);
 let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);let(initial,g)=m.gradient(&x,&y).unwrap();
 for i in [0,1,2*(l.n+3),2*(l.n+3)+1,l.bias-2,l.bias-1,l.bias,l.bias+1,l.bias+2,l.bias+3,l.aux,l.aux+24*l.a-1,l.end-1]{
 let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i}");}
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}
