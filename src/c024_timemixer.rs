//! Fixed multiscale history decomposition and trainable bidirectional temporal mixing.
use crate::{adam::Adam,c024_features::Track};
const C:usize=10;
const H:usize=8;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{MmB,MmC}
impl Recipe{
 pub fn track(self)->Track{match self{Self::MmB=>Track::B,Self::MmC=>Track::C}}
 pub fn lengths(self)->[usize;3]{let n=self.track().hours();[n,n/2,n/6]}
}
type Matrix=Vec<f64>;
pub fn decompose(r:Recipe,x:&[f64])->Result<([Matrix;3],[Matrix;3]),String>{
 if x.len()!=r.track().width()||x.iter().any(|v|!v.is_finite()){return Err("invalid multiscale input".into())}
 let ns=r.lengths();
 let raw:[Matrix;3]=std::array::from_fn(|k|{
 let factor=ns[0]/ns[k];
 (0..ns[k]*C).map(|i|{let t=i/C;let c=i%C;(0..factor).map(|j|x[(t*factor+j)*C+c]).sum::<f64>()/factor as f64}).collect()
 });
 let trend:[Matrix;3]=std::array::from_fn(|k|(0..ns[k]*C).map(|i|{let t=i/C;let c=i%C;(raw[k][t.saturating_sub(1)*C+c]+raw[k][i]+raw[k][(t+1).min(ns[k]-1)*C+c])/3.}).collect());
 let season=std::array::from_fn(|k|raw[k].iter().zip(&trend[k]).map(|(x,y)|x-y).collect());
 Ok((season,trend))
}
#[derive(Clone,Copy)]
struct Aff{off:usize,n:usize,m:usize}
impl Aff{
 fn alloc(off:&mut usize,n:usize,m:usize)->Self{let a=Self{off:*off,n,m};*off+=m*(n+1);a}
 fn f(self,w:&[f64],x:&[f64])->Vec<f64>{(0..self.m).map(|j|w[self.off+self.n*self.m+j]+(0..self.n).map(|i|w[self.off+j*self.n+i]*x[i]).sum::<f64>()).collect()}
 fn b(self,w:&[f64],g:&mut[f64],x:&[f64],dy:&[f64])->Vec<f64>{
 let mut dx=vec![0.;self.n];for j in 0..self.m{g[self.off+self.n*self.m+j]+=dy[j];for i in 0..self.n{g[self.off+j*self.n+i]+=dy[j]*x[i];dx[i]+=w[self.off+j*self.n+i]*dy[j];}}dx
 }
}
#[derive(Clone,Copy)]
struct Link{a:Aff,b:Aff}
impl Link{
 fn alloc(o:&mut usize,n:usize,m:usize)->Self{Self{a:Aff::alloc(o,n,H),b:Aff::alloc(o,H,m)}}
 fn forward(self,w:&[f64],src:&[f64],dst:&mut[f64]){
 for c in 0..C{let x:Vec<_>=(0..self.a.n).map(|i|src[i*C+c]).collect();let h:Vec<_>=self.a.f(w,&x).iter().map(|v|v.tanh()).collect();let p=self.b.f(w,&h);for i in 0..self.b.m{dst[i*C+c]+=p[i];}}
 }
 fn backward(self,w:&[f64],g:&mut[f64],src:&[f64],dy:&[f64],dx:&mut[f64]){
 for c in 0..C{
 let x:Vec<_>=(0..self.a.n).map(|i|src[i*C+c]).collect();let h:Vec<_>=self.a.f(w,&x).iter().map(|v|v.tanh()).collect();
 let d:Vec<_>=(0..self.b.m).map(|i|dy[i*C+c]).collect();let mut dh=self.b.b(w,g,&h,&d);
 for i in 0..H{dh[i]*=1.-h[i]*h[i];}
 let z=self.a.b(w,g,&x,&dh);for i in 0..self.a.n{dx[i*C+c]+=z[i];}
 }
 }
}
struct Layout{down:[Link;2],up:[Link;2],feature:[Aff;3],head:[Aff;3],end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let n=r.lengths();let mut o=0;
 let down=std::array::from_fn(|k|Link::alloc(&mut o,n[k],n[k+1]));
 let up=std::array::from_fn(|k|Link::alloc(&mut o,n[k+1],n[k]));
 let feature=std::array::from_fn(|_|Aff::alloc(&mut o,C,4));
 let head=std::array::from_fn(|k|Aff::alloc(&mut o,n[k]*4+4,24));
 Self{down,up,feature,head,end:o}}
}
#[derive(Clone)]
pub struct TimeMixer{pub recipe:Recipe,pub weights:Vec<f64>}
struct Tape{season:[Matrix;3],trend:[Matrix;3],combined:[Matrix;3],flat:[Matrix;3],point:[f64;24]}
impl TimeMixer{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut state=seed.max(1);
 for a in l.down.iter().chain(&l.up).flat_map(|v|[v.a,v.b]).chain(l.feature).chain(l.head){
 let s=(6./(a.n+a.m)as f64).sqrt();for v in &mut weights[a.off..a.off+a.n*a.m]{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*s;}
 }Self{recipe,weights}
 }
 pub fn save(&self)->Result<Vec<u8>,String>{
 let l=Layout::new(self.recipe);if self.weights.len()!=l.end||self.weights.iter().any(|v|!v.is_finite()){return Err("invalid TimeMixer weights".into())}
 let mut b=b"AEVC024Q\x01".to_vec();b.push(match self.recipe{Recipe::MmB=>0,Recipe::MmC=>1});
 for v in &self.weights{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
 let b=bytes.strip_prefix(b"AEVC024Q\x01").ok_or("bad TimeMixer magic")?;
 let l=Layout::new(recipe);let tag=match recipe{Recipe::MmB=>0,Recipe::MmC=>1};
 if b.len()!=1+8*l.end||b[0]!=tag{return Err("TimeMixer recipe or length mismatch".into())}
 let weights:Vec<_>=b[1..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();
 if weights.iter().any(|v|!v.is_finite()){return Err("nonfinite TimeMixer weight".into())}Ok(Self{recipe,weights})
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let w=&self.weights;if w.len()!=l.end||w.iter().any(|v|!v.is_finite()){return Err("invalid TimeMixer weights".into())}
 let (mut season,mut trend)=decompose(self.recipe,x)?;
 for k in 0..2{let (a,b)=season.split_at_mut(k+1);l.down[k].forward(w,&a[k],&mut b[0]);}
 for k in (0..2).rev(){let (a,b)=trend.split_at_mut(k+1);l.up[k].forward(w,&b[0],&mut a[k]);}
 let combined:[Matrix;3]=std::array::from_fn(|k|season[k].iter().zip(&trend[k]).map(|(a,b)|a+b).collect());
 let flat:[Matrix;3]=std::array::from_fn(|k|{
 let mut f:Vec<_>=combined[k].chunks_exact(C).flat_map(|row|l.feature[k].f(w,row).into_iter().map(|v|v.tanh())).collect();
 f.extend(&x[x.len()-4..]);f});
 let mut point=[0.;24];for k in 0..3{let p=l.head[k].f(w,&flat[k]);for j in 0..24{point[j]+=p[j];}}
 if point.iter().any(|v|!v.is_finite()){return Err("nonfinite TimeMixer prediction".into())}
 Ok(Tape{season,trend,combined,flat,point})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{Ok(self.tape(x)?.point)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let w=&self.weights;let t=self.tape(x)?;
 let mut loss=0.;let dy:Vec<_>=t.point.iter().zip(y).map(|(p,y)|{let e=p-y;loss+=e*e/24.;2.*e/24.}).collect();
 let mut g=vec![0.;l.end];let mut ds:[Matrix;3]=std::array::from_fn(|k|vec![0.;t.combined[k].len()]);
 for k in 0..3{
 let df=l.head[k].b(w,&mut g,&t.flat[k],&dy);
 for (i,row) in t.combined[k].chunks_exact(C).enumerate(){
 let d:Vec<_>=(0..4).map(|j|df[i*4+j]*(1.-t.flat[k][i*4+j].powi(2))).collect();
 let v=l.feature[k].b(w,&mut g,row,&d);ds[k][i*C..(i+1)*C].copy_from_slice(&v);
 }}
 let mut dt=ds.clone();
 // Reverse of the sequential forward passes: source adjoints accumulate.
 for k in (0..2).rev(){let (a,b)=ds.split_at_mut(k+1);l.down[k].backward(w,&mut g,&t.season[k],&b[0],&mut a[k]);}
 for k in 0..2{let (a,b)=dt.split_at_mut(k+1);l.up[k].backward(w,&mut g,&t.trend[k+1],&a[k],&mut b[0]);}
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite TimeMixer gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
 let(loss,g)=self.gradient(x,y)?;let n=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !n.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if n>5.{5./n}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn decomposition_reference(){
 for r in [Recipe::MmB,Recipe::MmC]{let mut x=vec![0.;r.track().width()];for t in 0..r.lengths()[0]{x[t*C]=t as f64;x[t*C+5]=if t%2==0{1.}else{0.};}
 let(s,t)=decompose(r,&x).unwrap();assert!((t[0][0]-1./3.).abs()<1e-12);assert!((s[0][0]+1./3.).abs()<1e-12);
 assert!((s[1][0]+t[1][0]-0.5).abs()<1e-12);assert!((s[2][0]+t[2][0]-2.5).abs()<1e-12);
 for i in 0..r.lengths()[2]{assert!((s[2][i*C+5]+t[2][i*C+5]-0.5).abs()<1e-12);}
 }}
 #[test]fn independent_bidirectional_reference_and_reload(){
 for r in [Recipe::MmB,Recipe::MmC]{
 let l=Layout::new(r);let mut m=TimeMixer{recipe:r,weights:vec![0.;l.end]};
 // Ramp in channel zero; all other channels and calendar zero.
 let mut x=vec![0.;r.track().width()];for t in 0..r.lengths()[0]{x[t*C]=t as f64;}
 // Every link reads source time zero into hidden zero, writes tanh to
 // destination time zero, channel-shared. All heads read feature zero at time zero.
 for link in l.down.iter().chain(&l.up){m.weights[link.a.off]=1.;m.weights[link.b.off]=1.;}
 for k in 0..3{m.weights[l.feature[k].off]=1.;m.weights[l.head[k].off]=1.;}
 // First-bin raw averages: 0, .5, 2.5; replicated-edge
 // trends: 1/3, 7/6, 4.5. Seasonal residuals: -1/3,-2/3,-2.
 let s0=-1.0_f64/3.;let s1=-2.0_f64/3.+s0.tanh();let s2=-2.+s1.tanh();
 let t2=4.5_f64;let t1=7.0_f64/6.+t2.tanh();let t0=1.0_f64/3.+t1.tanh();
 let expected=(s0+t0).tanh()+(s1+t1).tanh()+(s2+t2).tanh();
 let y=m.forward(&x).unwrap();assert!((y[0]-expected).abs()<1e-12,"{r:?} {} {expected}",y[0]);assert!(y[1..].iter().all(|&v|v==0.));
 let b=m.save().unwrap();let z=TimeMixer::load(&b,r).unwrap();assert_eq!(z.forward(&x).unwrap(),y);assert_eq!(z.save().unwrap(),b);
 assert!(TimeMixer::load(&b[..b.len()-1],r).is_err());
 let other=if r==Recipe::MmB{Recipe::MmC}else{Recipe::MmB};assert!(TimeMixer::load(&b,other).is_err());
 let mut bad=b.clone();let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(TimeMixer::load(&bad,r).is_err());
 }}
 #[test]fn gradient_and_learning(){
 for r in [Recipe::MmB,Recipe::MmC]{let mut m=TimeMixer::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);let(initial,g)=m.gradient(&x,&y).unwrap();
 for a in l.down.iter().chain(&l.up).flat_map(|v|[v.a,v.b]).chain(l.feature).chain(l.head){for i in [a.off,a.off+a.n*a.m-1,a.off+a.n*a.m]{
 let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i}");
 }}
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}

use crate::c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,Forecast,valid_input};
use std::time::{Duration,Instant};
pub struct TimeMixerAdapter{model:TimeMixer,cutoff:i64,scale:TargetScale}
impl TimeMixerAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid TimeMixer fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid TimeMixer training row or cutoff".into())}}
  let mut model=TimeMixer::new(recipe,cfg.seed);let mut opt=Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("TimeMixer fit deadline".into())}let r=&rows[i];model.step(&r.input.values,&r.target,&mut opt)?;}
  }
  if Instant::now()>=deadline{return Err("TimeMixer fit deadline".into())}
  model.save()?;Ok(Self{model,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024Y\x01").ok_or("bad TimeMixer adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid TimeMixer adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("TimeMixer metadata mismatch".into())}
  Ok(Self{model:TimeMixer::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl ModelAdapter for TimeMixerAdapter{
 fn track(&self)->Track{self.model.recipe.track()}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track(),input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let(mean,sd)=self.scale.values();let point=self.model.forward(&input.values)?.map(|v|v*sd+mean);
  let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024Y\x01".to_vec();let(mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.model.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::MmB,Recipe::MmC]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=TimeMixerAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();let b=m.save().unwrap();
  let z=TimeMixerAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(TimeMixerAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(TimeMixerAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
