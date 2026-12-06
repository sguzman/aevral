//! Compact patchwise depthwise convolution and grouped feature/variable mixing.
use crate::{adam::Adam,c024_features::Track};
const V:usize=10;const D:usize=4;const P:usize=6;const F:usize=V*D;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{McB,McC}
impl Recipe{
 pub fn track(self)->Track{match self{Self::McB=>Track::B,Self::McC=>Track::C}}
 fn patches(self)->usize{match self{Self::McB=>12,Self::McC=>28}}
}
#[derive(Clone,Copy)]
struct Aff{off:usize,n:usize,m:usize}
impl Aff{
 fn alloc(o:&mut usize,n:usize,m:usize)->Self{let a=Self{off:*o,n,m};*o+=m*(n+1);a}
 fn f(self,w:&[f64],x:&[f64],y:&mut[f64]){
 for j in 0..self.m{let mut s=w[self.off+self.n*self.m+j];for i in 0..self.n{s+=w[self.off+j*self.n+i]*x[i];}y[j]=s;}
 }
 fn b(self,w:&[f64],g:&mut[f64],x:&[f64],dy:&[f64],dx:&mut[f64]){
 for j in 0..self.m{g[self.off+self.n*self.m+j]+=dy[j];for i in 0..self.n{let k=self.off+j*self.n+i;g[k]+=dy[j]*x[i];dx[i]+=dy[j]*w[k];}}
 }
 fn init(self,w:&mut[f64],rng:&mut u64){let s=(6./(self.n+self.m)as f64).sqrt();for v in &mut w[self.off..self.off+self.n*self.m]{*v=rand(rng)*s;}}
}
fn rand(s:&mut u64)->f64{*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;2.*(*s>>11)as f64/(1u64<<53)as f64-1.}
#[derive(Clone,Copy)]
struct Dw{off:usize,k:usize}
impl Dw{
 fn alloc(o:&mut usize,k:usize)->Self{let a=Self{off:*o,k};*o+=F*(k+1);a}
 fn f(self,w:&[f64],x:&[f64],y:&mut[f64]){
 let n=x.len()/F;
 for t in 0..n{for c in 0..F{let o=self.off+c*(self.k+1);let mut s=w[o+self.k];for j in 0..self.k{let q=t as isize+j as isize-(self.k/2)as isize;if q>=0&&(q as usize)<n{s+=w[o+j]*x[q as usize*F+c];}}y[t*F+c]+=s;}}
 }
 fn b(self,w:&[f64],g:&mut[f64],x:&[f64],dy:&[f64],dx:&mut[f64]){
 let n=x.len()/F;
 for t in 0..n{for c in 0..F{let o=self.off+c*(self.k+1);let d=dy[t*F+c];g[o+self.k]+=d;for j in 0..self.k{let q=t as isize+j as isize-(self.k/2)as isize;if q>=0&&(q as usize)<n{let i=q as usize*F+c;g[o+j]+=d*x[i];dx[i]+=d*w[o+j];}}}}
 }
 fn init(self,w:&mut[f64],rng:&mut u64){let s=(3./self.k as f64).sqrt();for c in 0..F{let o=self.off+c*(self.k+1);for v in &mut w[o..o+self.k]{*v=rand(rng)*s;}}}
}
#[derive(Clone,Copy)]
struct Ffn{a:Aff,b:Aff}
impl Ffn{
 fn alloc(o:&mut usize,n:usize,h:usize)->Self{Self{a:Aff::alloc(o,n,h),b:Aff::alloc(o,h,n)}}
 fn f(self,w:&[f64],x:&[f64],y:&mut[f64]){let mut h=[0.;20];let h=&mut h[..self.a.m];self.a.f(w,x,h);for v in h.iter_mut(){*v=v.tanh();}self.b.f(w,h,y);}
 fn b(self,w:&[f64],g:&mut[f64],x:&[f64],dy:&[f64],dx:&mut[f64]){
 let mut h=[0.;20];let mut dh=[0.;20];let h=&mut h[..self.a.m];let dh=&mut dh[..self.a.m];self.a.f(w,x,h);for v in h.iter_mut(){*v=v.tanh();}
 self.b.b(w,g,h,dy,dh);for i in 0..h.len(){dh[i]*=1.-h[i]*h[i];}self.a.b(w,g,x,dh,dx);
 }
}
struct Layout{stem:Aff,dw:[Dw;2],feature:[Ffn;V],variable:[Ffn;D],head:Aff,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let mut o=0;let stem=Aff::alloc(&mut o,P,D);let dw=[Dw::alloc(&mut o,9),Dw::alloc(&mut o,3)];let feature=std::array::from_fn(|_|Ffn::alloc(&mut o,D,8));let variable=std::array::from_fn(|_|Ffn::alloc(&mut o,V,20));let head=Aff::alloc(&mut o,r.patches()*D+4,24);Self{stem,dw,feature,variable,head,end:o}}
}
#[derive(Clone)]
pub struct ModernTcn{pub recipe:Recipe,pub weights:Vec<f64>}
struct Tape{stem:Vec<f64>,conv:Vec<f64>,mixed:Vec<f64>,flat:Vec<f64>,point:[f64;24]}
impl ModernTcn{
 pub fn new(recipe:Recipe,seed:u64)->Self{let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut rng=seed.max(1);l.stem.init(&mut weights,&mut rng);for d in l.dw{d.init(&mut weights,&mut rng);}for f in l.feature.iter().chain(&l.variable){f.a.init(&mut weights,&mut rng);f.b.init(&mut weights,&mut rng);}l.head.init(&mut weights,&mut rng);Self{recipe,weights}}
 pub fn save(&self)->Result<Vec<u8>,String>{
 let l=Layout::new(self.recipe);if self.weights.len()!=l.end||self.weights.iter().any(|v|!v.is_finite()){return Err("invalid ModernTCN weights".into())}
 let mut b=b"AEVC024C\x01".to_vec();b.push(match self.recipe{Recipe::McB=>0,Recipe::McC=>1});for v in &self.weights{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
 let b=bytes.strip_prefix(b"AEVC024C\x01").ok_or("bad ModernTCN magic")?;let l=Layout::new(recipe);let tag=match recipe{Recipe::McB=>0,Recipe::McC=>1};
 if b.len()!=1+8*l.end||b[0]!=tag{return Err("ModernTCN recipe or length mismatch".into())}
 let weights:Vec<_>=b[1..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();
 if weights.iter().any(|v|!v.is_finite()){return Err("nonfinite ModernTCN weight".into())}Ok(Self{recipe,weights})
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let n=self.recipe.patches();let w=&self.weights;
 if x.len()!=self.recipe.track().width()||x.iter().any(|v|!v.is_finite())||w.len()!=l.end||w.iter().any(|v|!v.is_finite()){return Err("invalid ModernTCN input or weights".into())}
 let mut stem=vec![0.;n*F];
 for t in 0..n{for v in 0..V{let p:[f64;P]=std::array::from_fn(|j|x[(t*P+j)*V+v]);l.stem.f(w,&p,&mut stem[t*F+v*D..t*F+(v+1)*D]);}}
 let mut conv=vec![0.;n*F];for d in l.dw{d.f(w,&stem,&mut conv);}
 let mut mixed=vec![0.;n*F];for t in 0..n{for v in 0..V{let i=t*F+v*D;l.feature[v].f(w,&conv[i..i+D],&mut mixed[i..i+D]);}}
 let mut flat=Vec::with_capacity(n*D+4);
 for t in 0..n{for d in 0..D{let p:[f64;V]=std::array::from_fn(|v|mixed[t*F+v*D+d]);let mut q=[0.;V];l.variable[d].f(w,&p,&mut q);flat.push(stem[t*F+d]+q[0]);}}
 flat.extend_from_slice(&x[n*P*V..]);let mut point=[0.;24];l.head.f(w,&flat,&mut point);
 if point.iter().any(|v|!v.is_finite()){return Err("nonfinite ModernTCN forecast".into())}Ok(Tape{stem,conv,mixed,flat,point})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{Ok(self.tape(x)?.point)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let n=self.recipe.patches();let w=&self.weights;let t=self.tape(x)?;let mut loss=0.;
 let dy:[f64;24]=std::array::from_fn(|i|{let e=t.point[i]-y[i];loss+=e*e/24.;2.*e/24.});let mut g=vec![0.;l.end];let mut df=vec![0.;l.head.n];l.head.b(w,&mut g,&t.flat,&dy,&mut df);
 let mut ds=vec![0.;n*F];let mut dm=vec![0.;n*F];
 for p in 0..n{for d in 0..D{let p0:[f64;V]=std::array::from_fn(|v|t.mixed[p*F+v*D+d]);let mut q=[0.;V];q[0]=df[p*D+d];ds[p*F+d]+=q[0];let mut z=[0.;V];l.variable[d].b(w,&mut g,&p0,&q,&mut z);for v in 0..V{dm[p*F+v*D+d]+=z[v];}}}
 let mut dc=vec![0.;n*F];for p in 0..n{for v in 0..V{let i=p*F+v*D;l.feature[v].b(w,&mut g,&t.conv[i..i+D],&dm[i..i+D],&mut dc[i..i+D]);}}
 for d in l.dw{d.b(w,&mut g,&t.stem,&dc,&mut ds);}
 for p in 0..n{for v in 0..V{let a:[f64;P]=std::array::from_fn(|j|x[(p*P+j)*V+v]);let mut dx=[0.;P];let i=p*F+v*D;l.stem.b(w,&mut g,&a,&ds[i..i+D],&mut dx);}}
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite ModernTCN gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{let(loss,g)=self.gradient(x,y)?;let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !norm.is_finite(){return Err("nonfinite gradient norm".into())}let s=if norm>5.{5./norm}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)}
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn independent_reference_and_merged_kernel(){
 for r in [Recipe::McB,Recipe::McC]{let l=Layout::new(r);let mut m=ModernTcn{recipe:r,weights:vec![0.;l.end]};let mut x=vec![0.;r.track().width()];
 // Stem reads first hour of each patch; variable 0 and 1 use same stem.
 for p in 0..r.patches(){x[p*P*V]=p as f64;x[p*P*V+1]=2.*p as f64;}
 m.weights[l.stem.off]=1.;
 // Variable 1 feature 0: large kernel reads previous patch, small reads center.
 let c=D;let big=l.dw[0].off+c*10;let small=l.dw[1].off+c*4;
 m.weights[big+3]=2.;m.weights[small+1]=3.;m.weights[big+9]=0.5;m.weights[small+3]=0.25;
 m.weights[l.feature[1].a.off]=1.;m.weights[l.feature[1].b.off]=1.;
 // Cross-variable feature 0 reads variable 1 and writes temperature.
 m.weights[l.variable[0].a.off+1]=1.;m.weights[l.variable[0].b.off]=1.;
 m.weights[l.head.off+2*D]=1.;
 let z=m.forward(&x).unwrap();let expected=2.+(16.75_f64.tanh()).tanh();assert!((z[0]-expected).abs()<1e-12);assert!(z[1..].iter().all(|&v|v==0.));
 // Merge small kernel and bias into the centered large kernel.
 let t=m.tape(&x).unwrap();let mut w=m.weights.clone();for c in 0..F{let b=l.dw[0].off+c*10;let s=l.dw[1].off+c*4;for j in 0..3{w[b+3+j]+=w[s+j];}w[b+9]+=w[s+3];}
 let mut merged=vec![0.;t.stem.len()];l.dw[0].f(&w,&t.stem,&mut merged);assert!(merged.iter().zip(&t.conv).all(|(a,b)|(a-b).abs()<1e-12));
 }}
 #[test]fn strict_persistence(){
 for r in [Recipe::McB,Recipe::McC]{let m=ModernTcn::new(r,42);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();
 let bytes=m.save().unwrap();let z=ModernTcn::load(&bytes,r).unwrap();assert_eq!(m.forward(&x).unwrap(),z.forward(&x).unwrap());assert_eq!(bytes,z.save().unwrap());
 assert!(ModernTcn::load(&bytes[..bytes.len()-1],r).is_err());let other=if r==Recipe::McB{Recipe::McC}else{Recipe::McB};assert!(ModernTcn::load(&bytes,other).is_err());
 let mut bad=bytes;let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(ModernTcn::load(&bad,r).is_err());
 }}
 #[test]fn gradient_and_learning(){
 for r in [Recipe::McB,Recipe::McC]{let mut m=ModernTcn::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);let(initial,g)=m.gradient(&x,&y).unwrap();
 let mut ids=Vec::new();for a in std::iter::once(l.stem).chain(l.feature.iter().chain(&l.variable).flat_map(|f|[f.a,f.b])).chain(std::iter::once(l.head)){ids.extend([a.off,a.off+a.n*a.m-1,a.off+a.n*a.m]);}
 for d in l.dw{ids.extend([d.off,d.off+d.k,d.off+(F-1)*(d.k+1)+d.k]);}
 for i in ids{let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i}");}
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}

use crate::c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,Forecast,valid_input};
use std::time::{Duration,Instant};
pub struct ModernTcnAdapter{model:ModernTcn,cutoff:i64,scale:TargetScale}
impl ModernTcnAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  Self::fit_inner(recipe,cutoff,scale,rows,cfg,false)
 }
 pub fn fit_pooled(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig,sites:&[&str])->Result<Self,String>{
  crate::c024_model::validate_pooled(rows,sites)?;
  if !matches!(recipe,Recipe::McC){return Err("recipe not authorized for P06 pooled training".into())}
  Self::fit_inner(recipe,cutoff,scale,rows,cfg,true)
 }
 fn fit_inner(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig,pooled:bool)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||(!pooled&&rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin)){return Err("invalid ModernTcn fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid ModernTcn training row or cutoff".into())}}
  let mut model=ModernTcn::new(recipe,cfg.seed);let mut opt=crate::adam::Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("ModernTcn fit deadline".into())}let r=&rows[i];model.step(&r.input.values,&r.target,&mut opt)?;}
  }
  if Instant::now()>=deadline{return Err("ModernTcn fit deadline".into())}
  model.save()?;Ok(Self{model,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024D\x01").ok_or("bad ModernTcn adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid ModernTcn adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("ModernTcn metadata mismatch".into())}
  Ok(Self{model:ModernTcn::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl ModelAdapter for ModernTcnAdapter{
 fn track(&self)->Track{self.model.recipe.track()}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track(),input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let(mean,sd)=self.scale.values();let point=self.model.forward(&input.values)?.map(|v|v*sd+mean);
  let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024D\x01".to_vec();let(mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.model.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::McB,Recipe::McC]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=ModernTcnAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();let b=m.save().unwrap();
  let z=ModernTcnAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(ModernTcnAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(ModernTcnAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
