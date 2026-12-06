//! C024 model boundary: only normalized training targets enter fitting; prediction
//! accepts features alone. Dense adapter is a control, not an exotic architecture.
use crate::{c024_features::Track,dense::Dense,adam::Adam};
use std::time::{Duration,Instant};
pub const LEADS:usize=24;
pub const SUPPORT:usize=99;
#[derive(Clone,Debug)]
pub struct Input{pub origin:i64,pub values:Vec<f64>}
pub struct TrainRow{pub input:Input,pub target:[f64;LEADS]}
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct TargetScale{mean:f64,sd:f64}
impl TargetScale{
 pub fn new(mean:f64,sd:f64)->Result<Self,String>{if !mean.is_finite()||!sd.is_finite()||sd<=0.{return Err("invalid target scale".into())}Ok(Self{mean,sd})}
 pub fn values(self)->(f64,f64){(self.mean,self.sd)}
 pub fn normalize(self,y:[f64;LEADS])->Result<[f64;LEADS],String>{let a=y.map(|v|(v-self.mean)/self.sd);if a.iter().any(|v|!v.is_finite()){return Err("invalid target".into())}Ok(a)}
}
/// P06 target moments in deterministic core-site / origin / lead order.
pub fn pooled_target_scale(cutoff:i64,sites:&[(&str,&[(i64,[f64;LEADS])])])->Result<TargetScale,String>{
 if sites.len()!=8||cutoff<=0||cutoff%60!=0{return Err("invalid pooled target scale contract".into())}
 let n=sites[0].1.len();if n==0||n>1024{return Err("invalid target sample count".into())}
 let(mut count,mut mean,mut m2)=(0usize,0f64,0f64);
 for(i,(site,rows))in sites.iter().enumerate(){
  if *site!=CORE_SITES[i]||rows.len()!=n||rows.windows(2).any(|w|w[0].0>=w[1].0){return Err("invalid pooled target identity".into())}
  for(o,y)in *rows{
   if *o<0||*o%60!=0||o.checked_add(1440).ok_or("origin overflow")?>=cutoff{return Err("pooled targets cross cutoff".into())}
   for &v in y{if !v.is_finite(){return Err("nonfinite pooled target".into())}count+=1;let d=v-mean;mean+=d/count as f64;m2+=d*(v-mean);}
  }
 }
 if !m2.is_finite(){return Err("nonfinite pooled target moment".into())}
 TargetScale::new(mean,if m2<=0.{1.}else{(m2/count as f64).sqrt()})
}
pub struct Forecast{pub point:[f64;LEADS],pub support:Option<[[f64;SUPPORT];LEADS]>}
impl Forecast{
 pub fn validate(&self)->Result<(),String>{
  if self.point.iter().any(|x|!x.is_finite()){return Err("nonfinite point".into())}
  if let Some(s)=&self.support{for (p,row) in self.point.iter().zip(s){if row.iter().any(|x|!x.is_finite())||row.windows(2).any(|w|w[0]>w[1])||*p!=row[49]{return Err("invalid marginal support or median".into())}}}Ok(())
 }
}
pub trait ModelAdapter{
 fn track(&self)->Track;
 fn parameters(&self)->usize;
 fn predict(&self,input:&Input)->Result<Forecast,String>;
 fn save(&self)->Result<Vec<u8>,String>;
}
pub(crate) fn valid_input(track:Track,x:&Input)->Result<(),String>{
 if x.origin<0||x.origin%60!=0||x.origin>=crate::weather::minute_limit()-1440||x.values.len()!=track.width()||x.values.iter().any(|v|!v.is_finite()){return Err("invalid input".into())}Ok(())
}
#[derive(Clone,Copy,Debug)]
pub struct FitConfig{pub seed:u64,pub epochs:usize,pub time_limit:Duration}
/// P06 pooled identity: core sites only, equal sample counts, actual UTC origins unchanged.
pub const CORE_SITES:[&str;8]=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"];
pub(crate) fn validate_pooled(rows:&[TrainRow],sites:&[&str])->Result<(),String>{
 if rows.len()!=sites.len()||rows.is_empty()||rows.len()%8!=0||rows.len()>8192{return Err("invalid pooled count".into())}
 let n=rows.len()/8;
 for (i,site) in CORE_SITES.iter().enumerate(){
  let range=i*n..(i+1)*n;
  if sites[range.clone()].iter().any(|s|s!=site)||rows[range].windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid pooled site/origin identity".into())}
 }
 Ok(())
}
pub struct DenseControl{track:Track,cutoff:i64,scale:TargetScale,model:Dense}
impl DenseControl{
 fn dims(track:Track)->[usize;3]{[track.width(),64,LEADS]}
 pub fn fit(track:Track,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  Self::fit_inner(track,cutoff,scale,rows,cfg,false)
 }
 pub fn fit_pooled(track:Track,cutoff:i64,scale:TargetScale,rows:&[TrainRow],sites:&[&str],cfg:FitConfig)->Result<Self,String>{
  validate_pooled(rows,sites)?;if track!=Track::C{return Err("P06 requires track C".into())}Self::fit_inner(track,cutoff,scale,rows,cfg,true)
 }
 fn fit_inner(track:Track,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig,pooled:bool)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||(!pooled&&rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin)){return Err("invalid fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(track,&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid training row or cutoff".into())}}
  let mut model=Dense::new(&Self::dims(track),cfg.seed);
  let mut opt=Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{
    if Instant::now()>=deadline{return Err("fit deadline".into())}
    let r=&rows[i];
    let loss=model.adam_step_clipped(&r.input.values,&r.target,&mut opt,5.);
    if !loss.is_finite(){return Err("nonfinite training".into())}
   }
  }
  if !model.finite(){return Err("nonfinite model".into())}Ok(Self{track,cutoff,scale,model})
 }
 pub fn load(bytes:&[u8],expected:Track,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024D\x01").ok_or("bad control magic")?;
  if b.len()<25{return Err("truncated control header".into())}
  let tag=match expected{Track::A=>0,Track::B=>1,Track::C=>2};
  let read_i=|i|i64::from_le_bytes(b[i..i+8].try_into().unwrap());
  let read_f=|i|f64::from_le_bytes(b[i..i+8].try_into().unwrap());
  if cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit()||b[0]!=tag||read_i(1)!=cutoff||read_f(9).to_bits()!=scale.mean.to_bits()||read_f(17).to_bits()!=scale.sd.to_bits(){return Err("control metadata mismatch".into())}
  Ok(Self{track:expected,cutoff,scale,model:Dense::from_bytes(&b[25..],&Self::dims(expected))?})
 }
}
impl ModelAdapter for DenseControl{
 fn track(&self)->Track{self.track}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track,input)?;
  if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let point: [f64;LEADS]=self.model.predict(&input.values).try_into().map_err(|_|"bad output width")?;
  let f=Forecast{point:point.map(|v|v*self.scale.sd+self.scale.mean),support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024D\x01".to_vec();b.push(match self.track{Track::A=>0,Track::B=>1,Track::C=>2});
  b.extend(self.cutoff.to_le_bytes());b.extend(self.scale.mean.to_le_bytes());b.extend(self.scale.sd.to_le_bytes());b.extend(self.model.to_bytes()?);Ok(b)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn exact_reload_and_boundaries(){
  let s=TargetScale::new(10.,2.).unwrap();let track=Track::A;let cutoff=10000*60;
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;track.width()]},target:s.normalize([12.;24]).unwrap()}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=DenseControl::fit(track,cutoff,s,&rows,cfg).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;track.width()]};
  let bytes=m.save().unwrap();let restored=DenseControl::load(&bytes,track,cutoff,s).unwrap();
  assert_eq!(m.predict(&x).unwrap().point,restored.predict(&x).unwrap().point);
  assert_eq!(bytes,restored.save().unwrap());assert!(DenseControl::load(&bytes,Track::B,cutoff,s).is_err());
  assert!(DenseControl::load(&bytes[..bytes.len()-1],track,cutoff,s).is_err());
  assert!(DenseControl::fit(track,1440,s,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
 #[test]fn marginal_contract(){
  let mut f=Forecast{point:[2.;24],support:Some([[2.;99];24])};assert!(f.validate().is_ok());
  f.support.as_mut().unwrap()[0][1]=3.;assert!(f.validate().is_err());
 }
}

#[cfg(test)]
#[test]fn pooled_identity_contract(){let rows:Vec<_>=(0..8).map(|_|TrainRow{input:Input{origin:60,values:vec![0.;Track::C.width()]},target:[0.;24]}).collect();assert!(validate_pooled(&rows,&CORE_SITES).is_ok());let mut sites=CORE_SITES;sites[7]="NZAA";assert!(validate_pooled(&rows,&sites).is_err());let cfg=FitConfig{seed:42,epochs:1,time_limit:Duration::from_secs(30)};let scale=TargetScale::new(0.,1.).unwrap();assert!(DenseControl::fit(Track::C,6000,scale,&rows,cfg).is_err());assert!(DenseControl::fit_pooled(Track::C,6000,scale,&rows,&CORE_SITES,cfg).is_ok());assert!(DenseControl::fit_pooled(Track::C,1500,scale,&rows,&CORE_SITES,cfg).is_err());}

#[cfg(test)]
#[test]fn pooled_target_moments(){let data:Vec<_>=(0..8).map(|i|vec![(60,[i as f64;24])]).collect();let sites:Vec<_>=CORE_SITES.iter().zip(&data).map(|(id,r)|(*id,r.as_slice())).collect();let s=pooled_target_scale(6000,&sites).unwrap();assert!((s.values().0-3.5).abs()<1e-12);assert!((s.values().1-5.25f64.sqrt()).abs()<1e-12);assert!(pooled_target_scale(1500,&sites).is_err());let mut bad=sites.clone();bad[0].0="WSSS";assert!(pooled_target_scale(6000,&bad).is_err());}
