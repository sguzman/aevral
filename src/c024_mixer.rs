//! Compact TSMixer-style residual block with whole-window affine normalization.
use crate::{adam::Adam,c024_features::Track};
const T:usize=72;
const F:usize=16;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{TmA,TmB}
impl Recipe{
 pub fn track(self)->Track{match self{Self::TmA=>Track::A,Self::TmB=>Track::B}}
 fn channels(self)->usize{match self{Self::TmA=>1,Self::TmB=>10}}
 fn aux(self)->usize{match self{Self::TmA=>8,Self::TmB=>4}}
}
#[derive(Clone)]
pub struct Mixer{pub recipe:Recipe,pub weights:Vec<f64>}
struct Layout{n:usize,c:usize,h:usize,n1:usize,tem:usize,n2:usize,f1:usize,f2:usize,head:usize,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{
 let c=r.channels();let n=T*c;let h=T+r.aux();let n1=0;let tem=2*n;let n2=tem+T*(T+1);let f1=n2+2*n;let f2=f1+F*(c+1);let head=f2+c*(F+1);let end=head+24*(h+1);
 Self{n,c,h,n1,tem,n2,f1,f2,head,end}
 }
}
fn affine(w:&[f64],o:usize,x:&[f64],m:usize)->Vec<f64>{
 let n=x.len();(0..m).map(|j|w[o+n*m+j]+(0..n).map(|i|w[o+j*n+i]*x[i]).sum::<f64>()).collect()
}
fn affine_back(w:&[f64],g:&mut[f64],o:usize,x:&[f64],dy:&[f64])->Vec<f64>{
 let n=x.len();let m=dy.len();let mut dx=vec![0.;n];
 for j in 0..m{g[o+n*m+j]+=dy[j];for i in 0..n{g[o+j*n+i]+=dy[j]*x[i];dx[i]+=w[o+j*n+i]*dy[j];}}dx
}
struct Norm{z:Vec<f64>,y:Vec<f64>,inv:f64}
fn norm(w:&[f64],o:usize,x:&[f64])->Norm{
 let n=x.len();let mean=x.iter().sum::<f64>()/n as f64;
 let inv=(x.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n as f64+1e-5).sqrt().recip();
 let z:Vec<_>=x.iter().map(|v|(v-mean)*inv).collect();let y=(0..n).map(|i|w[o+i]*z[i]+w[o+n+i]).collect();Norm{z,y,inv}
}
fn norm_back(w:&[f64],g:&mut[f64],o:usize,t:&Norm,dy:&[f64])->Vec<f64>{
 let n=dy.len();let mut d=vec![0.;n];
 for i in 0..n{g[o+i]+=dy[i]*t.z[i];g[o+n+i]+=dy[i];d[i]=dy[i]*w[o+i];}
 let mean=d.iter().sum::<f64>()/n as f64;let dot=d.iter().zip(&t.z).map(|(a,b)|a*b).sum::<f64>()/n as f64;
 (0..n).map(|i|t.inv*(d[i]-mean-t.z[i]*dot)).collect()
}
struct Tape{a:Norm,b:Norm,tem:Vec<Vec<f64>>,features:Vec<Vec<f64>>,flat:Vec<f64>}
impl Mixer{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut state=seed.max(1);
 for o in [l.n1,l.n2]{weights[o..o+l.n].fill(1.);}
 for (o,n,m) in [(l.tem,T,T),(l.f1,l.c,F),(l.f2,F,l.c),(l.head,l.h,24)]{
 let s=(6./(n+m)as f64).sqrt();
 for v in &mut weights[o..o+n*m]{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*s;}
 }Self{recipe,weights}
 }
 pub fn save(&self)->Result<Vec<u8>,String>{
 let l=Layout::new(self.recipe);
 if self.weights.len()!=l.end||self.weights.iter().any(|v|!v.is_finite()){return Err("invalid mixer weights".into())}
 let mut b=b"AEVC024M\x01".to_vec();b.push(match self.recipe{Recipe::TmA=>0,Recipe::TmB=>1});
 for v in &self.weights{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
 let b=bytes.strip_prefix(b"AEVC024M\x01").ok_or("bad mixer magic")?;
 let l=Layout::new(recipe);let tag=match recipe{Recipe::TmA=>0,Recipe::TmB=>1};
 if b.len()!=1+8*l.end||b[0]!=tag{return Err("mixer recipe or length mismatch".into())}
 let weights:Vec<_>=b[1..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();
 if weights.iter().any(|v|!v.is_finite()){return Err("nonfinite mixer weights".into())}Ok(Self{recipe,weights})
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let w=&self.weights;
 if x.len()!=self.recipe.track().width()||w.len()!=l.end||x.iter().chain(w).any(|v|!v.is_finite()){return Err("invalid mixer input".into())}
 let a=norm(w,l.n1,&x[..l.n]);let mut r=x[..l.n].to_vec();let mut tem=Vec::new();
 for c in 0..l.c{
 let v:Vec<_>=(0..T).map(|t|a.y[t*l.c+c]).collect();let p=affine(w,l.tem,&v,T);
 for t in 0..T{r[t*l.c+c]+=p[t].max(0.);}
 tem.push(p);
 }
 let b=norm(w,l.n2,&r);let mut features=Vec::new();
 for t in 0..T{
 let h=affine(w,l.f1,&b.y[t*l.c..(t+1)*l.c],F);
 let act:Vec<_>=h.iter().map(|v|v.max(0.)).collect();let p=affine(w,l.f2,&act,l.c);
 for c in 0..l.c{r[t*l.c+c]+=p[c];}features.push(h);
 }
 let mut flat:Vec<_>=(0..T).map(|t|r[t*l.c]).collect();flat.extend(&x[l.n..]);
 if flat.len()!=l.h||flat.iter().any(|v|!v.is_finite()){return Err("invalid mixer representation".into())}
 Ok(Tape{a,b,tem,features,flat})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{
 let l=Layout::new(self.recipe);let t=self.tape(x)?;let p:[f64;24]=affine(&self.weights,l.head,&t.flat,24).try_into().unwrap();
 if p.iter().any(|v|!v.is_finite()){return Err("nonfinite mixer prediction".into())}Ok(p)
 }
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let w=&self.weights;let t=self.tape(x)?;
 let p=affine(w,l.head,&t.flat,24);let mut loss=0.;let dy:Vec<_>=p.iter().zip(y).map(|(p,y)|{let e=p-y;loss+=e*e/24.;2.*e/24.}).collect();
 let mut g=vec![0.;l.end];let df=affine_back(w,&mut g,l.head,&t.flat,&dy);
 let mut dr=vec![0.;l.n];let mut db=vec![0.;l.n];
 for i in 0..T{dr[i*l.c]=df[i];let act:Vec<_>=t.features[i].iter().map(|v|v.max(0.)).collect();
 let mut dh=affine_back(w,&mut g,l.f2,&act,&dr[i*l.c..(i+1)*l.c]);
 for j in 0..F{if t.features[i][j]<=0.{dh[j]=0.;}}
 let d=affine_back(w,&mut g,l.f1,&t.b.y[i*l.c..(i+1)*l.c],&dh);
 db[i*l.c..(i+1)*l.c].copy_from_slice(&d);
 }
 let d=norm_back(w,&mut g,l.n2,&t.b,&db);for i in 0..l.n{dr[i]+=d[i];}
 let mut da=vec![0.;l.n];
 for c in 0..l.c{
 let v:Vec<_>=(0..T).map(|i|t.a.y[i*l.c+c]).collect();
 let dp:Vec<_>=(0..T).map(|i|if t.tem[c][i]>0.{dr[i*l.c+c]}else{0.}).collect();
 let d=affine_back(w,&mut g,l.tem,&v,&dp);for i in 0..T{da[i*l.c+c]+=d[i];}
 }
 norm_back(w,&mut g,l.n1,&t.a,&da);
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite mixer gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
 let (loss,g)=self.gradient(x,y)?;let n=g.iter().fold(0.0_f64,|a,&b|a.hypot(b));if !n.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if n>5.{5./n}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn independent_forward_and_reload(){
 for r in [Recipe::TmA,Recipe::TmB]{
  let l=Layout::new(r);let mut m=Mixer{recipe:r,weights:vec![0.;l.end]};
  // Unit gamma, temporal output 0 = ReLU(normalized final hour)
  // feature hidden 0 = ReLU(second normalized first channel + 1).
  for o in [l.n1,l.n2]{m.weights[o..o+l.n].fill(1.);}
  m.weights[l.tem+T-1]=1.;m.weights[l.f1]=1.;m.weights[l.f1+l.c*F]=1.;
  m.weights[l.f2]=2.;m.weights[l.head]=1.;m.weights[l.head+T]=3.;
  let mut x=vec![0.;r.track().width()];x[(T-1)*l.c]=2.;x[l.n]=0.5;
  let n=l.n as f64;let mean=2./n;
  let v=(2.-mean)/((4./n-mean*mean)+1e-5).sqrt();
  // First temporal row receives v only in channel zero; other channels receive zero.
  let sum=v+2.;let sq=v*v+4.;let mean2=sum/n;
  let z=(v-mean2)/(sq/n-mean2*mean2+1e-5).sqrt();
  let expected=v+2.*(z+1.).max(0.)+1.5;
  let y=m.forward(&x).unwrap();assert!((y[0]-expected).abs()<1e-10,"{r:?}");
  assert!(y[1..].iter().all(|&v|v==0.));
  let b=m.save().unwrap();let z=Mixer::load(&b,r).unwrap();
  assert_eq!(z.forward(&x).unwrap(),y);assert_eq!(z.save().unwrap(),b);
  assert!(Mixer::load(&b[..b.len()-1],r).is_err());
  let other=if r==Recipe::TmA{Recipe::TmB}else{Recipe::TmA};assert!(Mixer::load(&b,other).is_err());
  let mut bad=b.clone();let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(Mixer::load(&bad,r).is_err());
 }
 }
 #[test]fn gradients_and_learning(){
 for r in [Recipe::TmA,Recipe::TmB]{
 let mut m=Mixer::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);
 let (initial,g)=m.gradient(&x,&y).unwrap();
 for i in [l.n1,l.n1+l.n,l.tem,l.tem+T*T,l.n2,l.n2+l.n,l.f1,l.f1+l.c*F,l.f2,l.f2+F*l.c,l.head,l.end-1]{
 let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;
 assert!(((p-q)/2e-6-g[i]).abs()<3e-6,"{r:?} {i}");
 }
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }
 }
}

use crate::c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,Forecast,valid_input};
use std::time::{Duration,Instant};
pub struct MixerAdapter{model:Mixer,cutoff:i64,scale:TargetScale}
impl MixerAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid mixer fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid mixer training row or cutoff".into())}}
  let mut model=Mixer::new(recipe,cfg.seed);let mut opt=Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("mixer fit deadline".into())}let r=&rows[i];model.step(&r.input.values,&r.target,&mut opt)?;}
  }
  if Instant::now()>=deadline{return Err("mixer fit deadline".into())}
  model.save()?;Ok(Self{model,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024X\x01").ok_or("bad mixer adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid mixer adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("mixer metadata mismatch".into())}
  Ok(Self{model:Mixer::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl ModelAdapter for MixerAdapter{
 fn track(&self)->Track{self.model.recipe.track()}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track(),input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let(mean,sd)=self.scale.values();let point=self.model.forward(&input.values)?.map(|v|v*sd+mean);
  let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024X\x01".to_vec();let(mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.model.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::TmA,Recipe::TmB]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=MixerAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();let b=m.save().unwrap();
  let z=MixerAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(MixerAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(MixerAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
