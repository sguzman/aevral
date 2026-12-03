//! Matched ridge baseline: mean squared normalized target error plus 0.01
//! times squared slope norm, unpenalized intercept. Centered normal equations,
//! deterministic Cholesky, shared factor across all 24 targets.
use crate::{c024_features::Track,c024_model::{valid_input,Input,TrainRow,TargetScale,Forecast,ModelAdapter}};
use std::time::{Duration,Instant};
pub const LAMBDA:f64=0.01;
pub struct Ridge{track:Track,cutoff:i64,scale:TargetScale,weights:Vec<f64>}
impl Ridge{
 pub fn fit(track:Track,cutoff:i64,scale:TargetScale,rows:&[TrainRow],limit:Duration)->Result<Self,String>{
  if rows.is_empty()||rows.len()>8192||limit.is_zero()||limit>Duration::from_secs(1800)||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit()||rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid ridge fit contract".into())}
  let deadline=Instant::now()+limit;
  let d=track.width();let n=rows.len() as f64;
  let mut mx=vec![0.;d];let mut my=[0.;24];
  for r in rows{
   valid_input(track,&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|x|!x.is_finite()){return Err("invalid ridge row".into())}
   for (m,x) in mx.iter_mut().zip(&r.input.values){*m+=x/n;}
   for j in 0..24{my[j]+=r.target[j]/n;}
  }
  let mut a=vec![0.;d*d];let mut b=vec![0.;d*24];let mut x=vec![0.;d];
  for r in rows{
   if Instant::now()>=deadline{return Err("ridge fit deadline".into())}
   for i in 0..d{x[i]=r.input.values[i]-mx[i];}
   for i in 0..d{
    let xi=x[i]/n;
    for j in 0..=i{a[i*d+j]+=xi*x[j];}
    for j in 0..24{b[i*24+j]+=xi*(r.target[j]-my[j]);}
   }
  }
  for i in 0..d{a[i*d+i]+=LAMBDA;}
  // In-place lower Cholesky, row-major.
  for i in 0..d{
   if Instant::now()>=deadline{return Err("ridge fit deadline".into())}
   for j in 0..=i{
    let mut v=a[i*d+j];for k in 0..j{v-=a[i*d+k]*a[j*d+k];}
    if i==j{if !v.is_finite()||v<=0.{return Err("invalid ridge pivot".into())}a[i*d+i]=v.sqrt();}
    else{a[i*d+j]=v/a[j*d+j];}
   }
  }
  for i in 0..d{for j in 0..24{
   let mut v=b[i*24+j];for k in 0..i{v-=a[i*d+k]*b[k*24+j];}b[i*24+j]=v/a[i*d+i];
  }}
  for i in (0..d).rev(){for j in 0..24{
   let mut v=b[i*24+j];for k in i+1..d{v-=a[k*d+i]*b[k*24+j];}b[i*24+j]=v/a[i*d+i];
  }}
  for j in 0..24{for i in 0..d{my[j]-=mx[i]*b[i*24+j];}}
  b.extend(my);
  if Instant::now()>=deadline||b.iter().any(|v|!v.is_finite()){return Err("ridge fit invalid or late".into())}
  Ok(Self{track,cutoff,scale,weights:b})
 }
 fn tag(track:Track)->u8{match track{Track::A=>0,Track::B=>1,Track::C=>2}}
 pub fn load(bytes:&[u8],track:Track,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024R\x01").ok_or("bad ridge magic")?;
  let (mean,sd)=scale.values();
  if cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit()||b.len()!=25+8*24*(track.width()+1)||b[0]!=Self::tag(track)||b[1..9]!=cutoff.to_le_bytes()||b[9..17]!=mean.to_le_bytes()||b[17..25]!=sd.to_le_bytes(){return Err("ridge metadata mismatch".into())}
  let weights:Vec<_>=b[25..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();
  if weights.iter().any(|v|!v.is_finite()){return Err("nonfinite ridge weights".into())}Ok(Self{track,cutoff,scale,weights})
 }
}
impl ModelAdapter for Ridge{
 fn track(&self)->Track{self.track}
 fn parameters(&self)->usize{self.weights.len()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track,input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let d=self.track.width();let (mean,sd)=self.scale.values();let point=std::array::from_fn(|j|{
   let v=self.weights[d*24+j]+(0..d).map(|i|self.weights[i*24+j]*input.values[i]).sum::<f64>();v*sd+mean
  });let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024R\x01".to_vec();b.push(Self::tag(self.track));let (mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());
  for v in &self.weights{if !v.is_finite(){return Err("invalid ridge weight".into())}b.extend(v.to_le_bytes());}Ok(b)
 }
}
#[cfg(test)]
#[test]fn analytic_ridge_and_reload(){
 let track=Track::A;let scale=TargetScale::new(10.,2.).unwrap();let cutoff=6000;
 let rows:Vec<_>=[-1.,1.].iter().enumerate().map(|(i,&v)|{let mut x=vec![0.;track.width()];x[0]=v+4.;TrainRow{input:Input{origin:i as i64*60,values:x},target:[3.+2.*v;24]}}).collect();
 let m=Ridge::fit(track,cutoff,scale,&rows,Duration::from_secs(30)).unwrap();
 let mut x=Input{origin:cutoff-60,values:vec![0.;track.width()]};x.values[0]=5.;
 let expected=10.+2.*(3.+2./1.01);
 assert!((m.predict(&x).unwrap().point[0]-expected).abs()<1e-10);
 let b=m.save().unwrap();let z=Ridge::load(&b,track,cutoff,scale).unwrap();
 assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
 assert!(Ridge::load(&b,Track::B,cutoff,scale).is_err());
 assert!(Ridge::fit(track,1440,scale,&rows,Duration::from_secs(30)).is_err());
}
