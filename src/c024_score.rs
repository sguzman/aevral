//! Independent C024 prediction-file audit, no predictor dependencies.
use std::io::BufRead;
#[derive(Clone,Copy,Debug,Default)]
pub struct Metric{pub n:usize,abs:f64,sq:f64,sum:f64}
impl Metric{
 fn add(&mut self,y:f64,p:f64)->Result<(),String>{
  let e=p-y;self.n+=1;self.abs+=e.abs();self.sq+=e*e;self.sum+=e;
  if !self.abs.is_finite()||!self.sq.is_finite()||!self.sum.is_finite(){return Err("nonfinite metric".into())}Ok(())
 }
 pub fn mae(self)->f64{self.abs/self.n as f64}
 pub fn rmse(self)->f64{(self.sq/self.n as f64).sqrt()}
 pub fn bias(self)->f64{self.sum/self.n as f64}
}
#[derive(Debug,PartialEq)]
pub struct Row{pub origin:i64,pub lead:usize,pub target:f64,pub prediction:f64}
pub fn read(r:impl BufRead)->Result<Vec<Row>,String>{
 let mut lines=r.lines();
 if lines.next().ok_or("missing header")?.map_err(|e|e.to_string())? != "origin,lead,target_c,prediction_c"{return Err("bad header".into())}
 let mut rows:Vec<Row>=Vec::new();
 for l in lines{
  let l=l.map_err(|e|e.to_string())?;let c:Vec<_>=l.split(',').collect();
  if c.len()!=4{return Err("bad row width".into())}
  let origin:i64=c[0].parse().map_err(|_|"bad origin")?;
  let lead:usize=c[1].parse().map_err(|_|"bad lead")?;
  let target:f64=c[2].parse().map_err(|_|"bad target")?;
  let prediction:f64=c[3].parse().map_err(|_|"bad prediction")?;
  if origin<0||origin%60!=0||origin>=crate::weather::minute_limit()-1440||!(1..=24).contains(&lead)||!target.is_finite()||!prediction.is_finite(){return Err("invalid prediction row".into())}
  match rows.last(){
   None if lead!=1=>return Err("first lead must be one".into()),
   Some(p) if p.lead<24 && (origin!=p.origin||lead!=p.lead+1)=>return Err("incomplete or unordered origin".into()),
   Some(p) if p.lead==24 && (origin<=p.origin||lead!=1)=>return Err("duplicate or unordered origin".into()),
   _=>{}
  }
  rows.push(Row{origin,lead,target,prediction});
 }
 if rows.last().map(|r|r.lead)!=Some(24){return Err("empty or incomplete predictions".into())}Ok(rows)
}
pub fn score(rows:&[Row])->Result<[Metric;25],String>{
 if rows.is_empty()||rows.len()%24!=0{return Err("incomplete predictions".into())}
 let mut m=[Metric::default();25];let mut previous=None;
 for group in rows.chunks_exact(24){
  let origin=group[0].origin;
  if origin<0||origin%60!=0||origin>=crate::weather::minute_limit()-1440||previous.is_some_and(|p|origin<=p){return Err("invalid origin".into())}
  for(i,r)in group.iter().enumerate(){
   if r.origin!=origin||r.lead!=i+1||!r.target.is_finite()||!r.prediction.is_finite(){return Err("invalid group".into())}
   m[0].add(r.target,r.prediction)?;m[i+1].add(r.target,r.prediction)?;
  }previous=Some(origin);
 }Ok(m)
}
pub fn paired(a:&[Row],b:&[Row])->Result<([Metric;25],[Metric;25]),String>{
 if a.len()!=b.len()||a.iter().zip(b).any(|(x,y)|x.origin!=y.origin||x.lead!=y.lead||x.target.to_bits()!=y.target.to_bits()){return Err("unmatched keys or targets".into())}
 Ok((score(a)?,score(b)?))
}
#[cfg(test)]
mod tests{
 use super::*;
 fn fixture()->String{
  let mut s=String::from("origin,lead,target_c,prediction_c\n");
  for o in [60,120]{for h in 1..=24{s.push_str(&format!("{o},{h},10,{}\n",if o==60{11}else{8}));}}s
 }
 #[test]fn known_answer(){let s=fixture();let r=read(s.as_bytes()).unwrap();let m=score(&r).unwrap();assert_eq!(m[0].n,48);for a in &m{assert_eq!(a.mae(),1.5);assert_eq!(a.bias(),-0.5);assert_eq!(a.rmse(),2.5f64.sqrt());}assert!(paired(&r,&r).is_ok());}
 #[test]fn malformed(){let s=fixture();for x in [s.replace("60,1,10,11\n",""),s.replace("60,2,10,11","60,1,10,11"),s.replace("120,1,10,8","60,1,10,8"),s.replace("120,24,10,8\n",""),s.replace("60,1,10,11","60,1,NaN,11")]{assert!(read(x.as_bytes()).is_err());}let a=read(s.as_bytes()).unwrap();let b=read(s.replace("60,1,10,11","60,1,12,11").as_bytes()).unwrap();assert!(paired(&a,&b).is_err());}
}
