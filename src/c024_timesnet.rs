//! Observed-only spectral period selection and shared periodic 2D convolution.
use crate::c024_features::Track;
use std::sync::OnceLock;
const N:usize=72;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{TnA,TnB}
impl Recipe{
 pub fn track(self)->Track{match self{Self::TnA=>Track::A,Self::TnB=>Track::B}}
 pub fn channels(self)->usize{match self{Self::TnA=>1,Self::TnB=>10}}
}
type FourierTable=[[(f64,f64);N];36];
static FOURIER:OnceLock<FourierTable>=OnceLock::new();
pub fn periods(temp:&[f64])->Result<[(usize,f64);2],String>{
 if temp.len()!=N||temp.iter().any(|v|!v.is_finite()){return Err("invalid temperature history".into())}
 let table=FOURIER.get_or_init(||std::array::from_fn(|k|std::array::from_fn(|t|{
 let a=std::f64::consts::TAU*((k+1)*t)as f64/N as f64;(a.cos(),-a.sin())
 })));
 // Centering removes numerical leakage of a constant into non-DC bins.
 let mean=temp.iter().sum::<f64>()/N as f64;
 let mut amps:Vec<_>=table.iter().enumerate().map(|(k,row)|{
 let (re,im)=row.iter().zip(temp).fold((0.,0.),|(r,i),(&(c,s),&v)|(r+(v-mean)*c,i+(v-mean)*s));
 (k+1,re.hypot(im)/N as f64)
 }).collect();
 if amps.iter().any(|a|!a.1.is_finite()){return Err("nonfinite spectrum".into())}
 amps.sort_by(|a,b|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
 let q=(amps[1].1-amps[0].1).exp();Ok([(N/amps[0].0,1./(1.+q)),(N/amps[1].0,q/(1.+q))])
}
pub fn pad_history(x:&[f64],channels:usize,p:usize)->Result<Vec<f64>,String>{
 if channels==0||p==0||p>N||x.len()!=N*channels{return Err("invalid periodic layout".into())}
 let mut z=x.to_vec();z.resize(N.div_ceil(p)*p*channels,0.);Ok(z)
}
#[derive(Clone,Copy)]
struct Conv{off:usize,cin:usize,cout:usize,k:usize}
impl Conv{
 fn alloc(o:&mut usize,cin:usize,cout:usize,k:usize)->Self{let a=Self{off:*o,cin,cout,k};*o+=cout*(cin*k*k+1);a}
 fn wi(self,oc:usize,ic:usize,dy:usize,dx:usize)->usize{self.off+((oc*self.k+dy)*self.k+dx)*self.cin+ic}
 fn bi(self,oc:usize)->usize{self.off+self.cout*self.cin*self.k*self.k+oc}
 fn neighbor(self,t:usize,dy:usize,dx:usize,p:usize,rows:usize)->Option<usize>{
 let y=(t/p)as isize+dy as isize-(self.k/2)as isize;
 let x=(t%p)as isize+dx as isize-(self.k/2)as isize;
 if y<0||x<0||y>=rows as isize||x>=p as isize{None}else{Some(y as usize*p+x as usize)}
 }
 fn forward(self,w:&[f64],x:&[f64],p:usize,out:&mut[f64]){
 let nt=x.len()/self.cin;let rows=nt/p;
 for t in 0..nt{for oc in 0..self.cout{
 let mut v=w[self.bi(oc)];
 for dy in 0..self.k{for dx in 0..self.k{if let Some(s)=self.neighbor(t,dy,dx,p,rows){
 for ic in 0..self.cin{v+=w[self.wi(oc,ic,dy,dx)]*x[s*self.cin+ic];}
 }}}
 out[t*self.cout+oc]+=0.5*v;
 }}
 }
 fn backward(self,w:&[f64],g:&mut[f64],x:&[f64],p:usize,dyout:&[f64],dxin:&mut[f64]){
 let nt=x.len()/self.cin;let rows=nt/p;
 for t in 0..nt{for oc in 0..self.cout{
 let d=0.5*dyout[t*self.cout+oc];g[self.bi(oc)]+=d;
 for dy in 0..self.k{for dx in 0..self.k{if let Some(s)=self.neighbor(t,dy,dx,p,rows){
 for ic in 0..self.cin{let i=self.wi(oc,ic,dy,dx);g[i]+=d*x[s*self.cin+ic];dxin[s*self.cin+ic]+=d*w[i];}
 }}}
 }}
 }
}
struct Layout{first:[Conv;2],second:[Conv;2],head:usize,head_n:usize,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let mut o=0;let c=r.channels();let first=[Conv::alloc(&mut o,c,4,1),Conv::alloc(&mut o,c,4,3)];let second=[Conv::alloc(&mut o,4,c,1),Conv::alloc(&mut o,4,c,3)];let head=o;let head_n=N+if c==1{8}else{4};let end=o+24*(head_n+1);Self{first,second,head,head_n,end}}
}
#[derive(Clone)]
pub struct TimesNet{pub recipe:Recipe,pub weights:Vec<f64>}
struct Branch{p:usize,alpha:f64,x:Vec<f64>,h:Vec<f64>}
struct Tape{branches:Vec<Branch>,flat:Vec<f64>,point:[f64;24]}
impl TimesNet{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut state=seed.max(1);
 let mut fill=|slice:&mut[f64],fan:usize|{let s=(6./fan as f64).sqrt();for v in slice{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*s;}};
 for a in l.first.iter().chain(&l.second){fill(&mut weights[a.off..a.bi(0)],(a.cin+a.cout)*a.k*a.k);}
 fill(&mut weights[l.head..l.head+24*l.head_n],l.head_n+24);
 Self{recipe,weights}
 }
 pub fn save(&self)->Result<Vec<u8>,String>{
 let l=Layout::new(self.recipe);if self.weights.len()!=l.end||self.weights.iter().any(|v|!v.is_finite()){return Err("invalid TimesNet weights".into())}
 let mut b=b"AEVC024N\x01".to_vec();b.push(match self.recipe{Recipe::TnA=>0,Recipe::TnB=>1});for v in &self.weights{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
 let b=bytes.strip_prefix(b"AEVC024N\x01").ok_or("bad TimesNet magic")?;let l=Layout::new(recipe);let tag=match recipe{Recipe::TnA=>0,Recipe::TnB=>1};
 if b.len()!=1+8*l.end||b[0]!=tag{return Err("TimesNet recipe or length mismatch".into())}
 let weights:Vec<_>=b[1..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();
 if weights.iter().any(|v|!v.is_finite()){return Err("nonfinite TimesNet weight".into())}Ok(Self{recipe,weights})
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,input:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let c=self.recipe.channels();let w=&self.weights;
 if input.len()!=self.recipe.track().width()||input.iter().any(|v|!v.is_finite())||w.len()!=l.end||w.iter().any(|v|!v.is_finite()){return Err("invalid TimesNet input or weights".into())}
 let history=&input[..N*c];let temp:Vec<_>=history.chunks_exact(c).map(|r|r[0]).collect();let mut flat=temp.clone();let mut branches=Vec::new();
 for(p,alpha)in periods(&temp)?{
 let x=pad_history(history,c,p)?;let nt=x.len()/c;let mut h=vec![0.;nt*4];
 for a in l.first{a.forward(w,&x,p,&mut h);}for v in &mut h{*v=v.tanh();}
 let mut z=vec![0.;nt*c];for a in l.second{a.forward(w,&h,p,&mut z);}
 for t in 0..N{flat[t]+=alpha*z[t*c];}branches.push(Branch{p,alpha,x,h});
 }
 flat.extend_from_slice(&input[N*c..]);let point=std::array::from_fn(|j|w[l.head+24*l.head_n+j]+(0..l.head_n).map(|i|w[l.head+j*l.head_n+i]*flat[i]).sum::<f64>());
 if point.iter().any(|v|!v.is_finite()){return Err("nonfinite TimesNet forecast".into())}
 Ok(Tape{branches,flat,point})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{Ok(self.tape(x)?.point)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let c=self.recipe.channels();let w=&self.weights;let t=self.tape(x)?;let mut g=vec![0.;l.end];let mut df=vec![0.;l.head_n];let mut loss=0.;
 for j in 0..24{let e=t.point[j]-y[j];loss+=e*e/24.;let d=2.*e/24.;g[l.head+24*l.head_n+j]+=d;
 for i in 0..l.head_n{let k=l.head+j*l.head_n+i;g[k]+=d*t.flat[i];df[i]+=d*w[k];}}
 for b in t.branches{
 let nt=b.x.len()/c;let mut dz=vec![0.;nt*c];for i in 0..N{dz[i*c]=b.alpha*df[i];}
 let mut dh=vec![0.;nt*4];for a in l.second{a.backward(w,&mut g,&b.h,b.p,&dz,&mut dh);}
 for(i,v)in dh.iter_mut().enumerate(){*v*=1.-b.h[i]*b.h[i];}
 let mut dx=vec![0.;b.x.len()];for a in l.first{a.backward(w,&mut g,&b.x,b.p,&dh,&mut dx);}
 }
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite TimesNet gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut crate::adam::Adam)->Result<f64,String>{
 let(loss,g)=self.gradient(x,y)?;let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !norm.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if norm>5.{5./norm}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn spectral_layout(){
 let x:Vec<_>=(0..N).map(|t|4.*(std::f64::consts::TAU*3.*t as f64/N as f64).cos()+2.*(std::f64::consts::TAU*5.*t as f64/N as f64).sin()).collect();
 let p=periods(&x).unwrap();assert_eq!([p[0].0,p[1].0],[24,14]);assert!((p[0].1-1./(1.+(-1.0_f64).exp())).abs()<1e-12);
 assert_eq!(periods(&[2.;N]).unwrap(),[(72,0.5),(36,0.5)]);
 let z=pad_history(&x,1,14).unwrap();assert_eq!(z.len(),84);assert_eq!(&z[..N],&x);assert!(z[N..].iter().all(|&v|v==0.));
 }
 #[test]fn independent_periodic_reference_and_reload(){
 for r in [Recipe::TnA,Recipe::TnB]{
 let l=Layout::new(r);let c=r.channels();let mut m=TimesNet{recipe:r,weights:vec![0.;l.end]};
 let mut x=vec![0.;r.track().width()];for t in 0..N{x[t*c]=4.*(std::f64::consts::TAU*3.*t as f64/N as f64).cos()+2.*(std::f64::consts::TAU*5.*t as f64/N as f64).sin();}
 // First inception reads center and previous cycle; second reads center
 // and previous phase. Factors 2 cancel the inception averaging.
 m.weights[l.first[0].wi(0,0,0,0)]=2.;
 m.weights[l.first[1].wi(0,0,0,1)]=2.;
 m.weights[l.second[0].wi(0,0,0,0)]=2.;
 m.weights[l.second[1].wi(0,0,1,0)]=2.;
 // Time 25 tests nontrivial phase and preceding cycle for both periods.
 let t=25; m.weights[l.head+t]=1.;
 let alpha=1./(1.+(-1.0_f64).exp());
 let branch=|p:usize|{
 let h=|i:usize|{let current=x[i*c];let prev=if i>=p{x[(i-p)*c]}else{0.};(current+prev).tanh()};
 h(t)+if t%p>0{h(t-1)}else{0.}
 };
 let expected=x[t*c]+alpha*branch(24)+(1.-alpha)*branch(14);
 let y=m.forward(&x).unwrap();assert!((y[0]-expected).abs()<1e-12);assert!(y[1..].iter().all(|&v|v==0.));
 let bytes=m.save().unwrap();let restored=TimesNet::load(&bytes,r).unwrap();assert_eq!(restored.forward(&x).unwrap(),y);assert_eq!(restored.save().unwrap(),bytes);
 assert!(TimesNet::load(&bytes[..bytes.len()-1],r).is_err());
 let other=if r==Recipe::TnA{Recipe::TnB}else{Recipe::TnA};assert!(TimesNet::load(&bytes,other).is_err());
 let mut bad=bytes;let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(TimesNet::load(&bad,r).is_err());
 }}
 #[test]fn gradient_and_learning(){
 for r in [Recipe::TnA,Recipe::TnB]{let mut m=TimesNet::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);let(initial,g)=m.gradient(&x,&y).unwrap();
 let mut ids=vec![l.head,l.head+24*l.head_n-1,l.head+24*l.head_n];for a in l.first.iter().chain(&l.second){ids.extend([a.off,a.bi(0)-1,a.bi(0)]);}
 for i in ids{let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i}");}
 let mut opt=crate::adam::Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}

use crate::c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,Forecast,valid_input};
use std::time::{Duration,Instant};
pub struct TimesNetAdapter{model:TimesNet,cutoff:i64,scale:TargetScale}
impl TimesNetAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid TimesNet fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid TimesNet training row or cutoff".into())}}
  let mut model=TimesNet::new(recipe,cfg.seed);let mut opt=crate::adam::Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("TimesNet fit deadline".into())}let r=&rows[i];model.step(&r.input.values,&r.target,&mut opt)?;}
  }
  if Instant::now()>=deadline{return Err("TimesNet fit deadline".into())}
  model.save()?;Ok(Self{model,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024Z\x01").ok_or("bad TimesNet adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid TimesNet adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("TimesNet metadata mismatch".into())}
  Ok(Self{model:TimesNet::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl ModelAdapter for TimesNetAdapter{
 fn track(&self)->Track{self.model.recipe.track()}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track(),input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let(mean,sd)=self.scale.values();let point=self.model.forward(&input.values)?.map(|v|v*sd+mean);
  let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024Z\x01".to_vec();let(mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.model.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::TnA,Recipe::TnB]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=TimesNetAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();let b=m.save().unwrap();
  let z=TimesNetAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(TimesNetAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(TimesNetAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
