//! C024 P01: causal, station-bound multivariate history, independent of targets.
use crate::{features::tournament::{station::StationBins,OriginScales},weather::Station};
pub const CHANNELS:usize=5;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Track{A,B,C}
impl Track{
 pub fn hours(self)->usize{match self{Self::A|Self::B=>72,Self::C=>168}}
 pub fn width(self)->usize{match self{Self::A=>80,_=>10*self.hours()+4}}
}
#[derive(Clone,Copy,Debug,Default,PartialEq)]
pub struct Moment{pub n:usize,pub mean:f64,m2:f64}
impl Moment{
 fn add(&mut self,x:f64)->Result<(),String>{
  self.n+=1;let d=x-self.mean;self.mean+=d/self.n as f64;self.m2+=d*(x-self.mean);
  if !self.mean.is_finite()||!self.m2.is_finite(){return Err("nonfinite moment".into())}Ok(())
 }
 pub fn sd(self)->f64{if self.n==0||self.m2<=0.{1.}else{(self.m2/self.n as f64).sqrt()}}
}
pub type Hour=[Option<f64>;CHANNELS];
/// A's original eligibility is required; no future or target access.
pub fn history(data:&StationBins,station:&Station,origin:i64,track:Track)->Result<Vec<Hour>,String>{
 if &data.station!=station{return Err("station mismatch".into())}
 if data.first%60!=0||data.last<data.first||data.bins.len() as i64!=(data.last-data.first)/60+1{return Err("invalid archive layout".into())}
 data.origin(origin)?;
 let mut result=Vec::with_capacity(track.hours());
 for lag in (0..track.hours()).rev(){
  let t=origin-lag as i64*60;
  if t<data.first{result.push([None;CHANNELS]);continue}
  let ix=((t-data.first)/60)as usize;
  let row=match data.bins.get(ix).ok_or("history outside archive")?{
   None=>[None;CHANNELS],
   Some(r)=>{
    if r.minute<t-59||r.minute>t{return Err("noncausal report timestamp".into())}
    let [u,v]=r.wind_ms.map(|w|w.map(Some)).unwrap_or([None,None]);
    [r.temperature,r.dew_c,r.pressure_hpa,u,v].map(|x|x.filter(|v|v.is_finite()))
   }
  };result.push(row)
 }
 Ok(result)
}
#[derive(Clone,Debug)]
pub struct HistoryScales{station:Station,track:Track,pub cutoff:i64,pub moments:[Moment;CHANNELS]}
impl HistoryScales{
 pub fn fit(data:&StationBins,station:&Station,track:Track,cutoff:i64,origins:&[i64])->Result<Self,String>{
  if track==Track::A||origins.is_empty()||cutoff%60!=0||cutoff>data.last+60||origins.windows(2).any(|p|p[0]>=p[1]){return Err("invalid scaling contract".into())}
  let mut moments=[Moment::default();CHANNELS];
  for &origin in origins{
   if origin.checked_add(24*60).ok_or("origin overflow")?>=cutoff{return Err("training labels cross cutoff".into())}
   for hour in history(data,station,origin,track)?{
    for (m,x) in moments.iter_mut().zip(hour){if let Some(v)=x{m.add(v)?}}
   }
  }
  Ok(Self{station:station.clone(),track,cutoff,moments})
 }
 pub fn encode(&self,data:&StationBins,origin:i64)->Result<Vec<f64>,String>{
  let mut x=Vec::with_capacity(self.track.width());
  for hour in history(data,&self.station,origin,self.track)?{
   for (m,v) in self.moments.iter().zip(hour){x.push(v.map(|v|(v-m.mean)/m.sd()).unwrap_or(0.))}
   x.extend(hour.map(|v|if v.is_some(){1.}else{0.}));
  }
  x.extend(crate::windows::Calendar::Both.features(origin));
  if x.len()!=self.track.width()||x.iter().any(|v|!v.is_finite()){return Err("invalid encoded history".into())}
  Ok(x)
 }
}
pub fn encode_a(data:&StationBins,station:&Station,origin:i64,scales:OriginScales)->Result<Vec<f64>,String>{
 if &data.station!=station{return Err("station mismatch".into())}
 Ok(scales.encode(&data.origin(origin)?)?.x.to_vec())
}
#[cfg(test)]
mod tests{
 use super::*;use crate::{covariates::Weather,weather::minute};
 fn fixture()->StationBins{
  let first=minute("2023-01-01 01:00").unwrap();
  let bins=(0..400).map(|i|Some(Weather{minute:first+i*60-1,temperature:Some(i as f64),dew_c:Some(2.),pressure_hpa:Some(1000.+i as f64),wind_ms:Some([3.,4.])})).collect();
  StationBins{station:Station::new("SEA").unwrap(),first,last:first+399*60,bins,quarantined:vec![]}
 }
 #[test]fn shape_and_suffix(){
  let d=fixture();let o=d.first+80*60;
  let b=history(&d,&d.station,o,Track::B).unwrap();let c=history(&d,&d.station,o,Track::C).unwrap();
  assert_eq!(b,&c[96..]);assert_eq!(c[0],[None;5]);assert_eq!(b[0][0],Some(9.));assert_eq!(b[71][0],Some(80.));
  for track in [Track::B,Track::C]{let s=HistoryScales::fit(&d,&d.station,track,o+25*60,&[o]).unwrap();assert_eq!(s.encode(&d,o).unwrap().len(),track.width());assert_eq!(s.moments[1].sd(),1.);}
 }
 #[test]fn masks_and_future_poison(){
  let mut d=fixture();let o=d.first+100*60;let cutoff=o+25*60;
  d.bins[50].as_mut().unwrap().dew_c=None;d.bins[51].as_mut().unwrap().pressure_hpa=Some(f64::NAN);
  let a=HistoryScales::fit(&d,&d.station,Track::B,cutoff,&[o]).unwrap();let x=a.encode(&d,o).unwrap();
  assert_eq!(x[21*10+1],0.);assert_eq!(x[21*10+6],0.);assert_eq!(x[22*10+7],0.);
  for r in d.bins[101..].iter_mut().flatten(){r.temperature=Some(-999.);}
  let b=HistoryScales::fit(&d,&d.station,Track::B,cutoff,&[o]).unwrap();assert_eq!(a.moments,b.moments);assert_eq!(x,b.encode(&d,o).unwrap());
  d.bins[40].as_mut().unwrap().minute=o+1;assert!(b.encode(&d,o).is_err());
 }
 #[test]fn boundaries_and_a_parity(){
  let d=fixture();let o=d.first+100*60;let cutoff=o+25*60;
  assert!(HistoryScales::fit(&d,&d.station,Track::B,o+24*60,&[o]).is_err());
  assert!(HistoryScales::fit(&d,&d.station,Track::B,cutoff,&[o,o]).is_err());
  assert!(history(&d,&Station::new("LAX").unwrap(),o,Track::B).is_err());
  let scales=OriginScales::from_values([0.,1.,0.,1.,0.,1.,0.,1.,0.,1.]).unwrap();
  assert_eq!(encode_a(&d,&d.station,o,scales).unwrap(),scales.encode(&d.origin(o).unwrap()).unwrap().x.to_vec());
 }
}
