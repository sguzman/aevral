//! C021 common causal hourly demand cohort and calendar-aware baselines.
use crate::weather;
use std::{io::BufRead,collections::BTreeMap};
pub const HISTORY:usize=168;
pub const HORIZON:usize=24;
pub const LAG:usize=2;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Split{Train,Validation,Test}
impl Split{pub fn name(self)->&'static str{match self{Self::Train=>"train",Self::Validation=>"validation",Self::Test=>"test"}}}
fn date(s:&str)->i64{weather::minute(s).unwrap()}
pub fn partition(t:i64)->Option<Split>{
 let first=t+60;let last=t+1440;
 let v=date("2022-01-01 00:00");let z=date("2024-01-01 00:00");let stop=date("2026-01-01 00:00");
 if first<date("2016-01-01 00:00")||last>=stop{None}
 else if last<v{Some(Split::Train)}else if first>=v&&last<z{Some(Split::Validation)}else if first>=z{Some(Split::Test)}else{None}
}
#[derive(Clone,Copy,Debug)]
pub struct Hour{pub demand:Option<f64>,pub operator:Option<f64>}
pub struct Grid{pub start:i64,pub hours:Vec<Hour>}
fn parse_mw(s:&str)->Result<Option<f64>,String>{
 if s.is_empty(){return Ok(None)}let v=s.parse::<f64>().map_err(|_|format!("bad MW {s}"))?;
 if !v.is_finite(){return Err("nonfinite MW".into())}Ok(Some(v))
}
impl Grid{
 pub fn read(reader:impl BufRead)->Result<Self,String>{
  let mut lines=reader.lines();
  if lines.next().ok_or("empty grid")?.map_err(|e|e.to_string())? != "utc_minute,utc_end,local_end,demand_mw,operator_forecast_mw,status"{return Err("invalid grid header".into())}
  let start=date("2016-01-01 00:00");let mut hours=Vec::new();
  for line in lines{let line=line.map_err(|e|e.to_string())?;let p=line.split(',').collect::<Vec<_>>();
   let t=start+hours.len()as i64*60;
   if p.len()!=6||p[0].parse::<i64>().ok()!=Some(t)||weather::minute(p[1])?!=t{return Err(format!("bad grid row at {t}"))}
   let d=parse_mw(p[3])?;let f=parse_mw(p[4])?;
   match p[5]{
    "reported"=>{if weather::minute(p[2])?!=local_minute(t){return Err(format!("local calendar mismatch at {t}"))}},
    "absent"|"conflict"=>{if d.is_some()||f.is_some()||!p[2].is_empty(){return Err("invalid missing row".into())}},
    _=>return Err("unknown grid status".into())
   }
   hours.push(Hour{demand:d.filter(|x|*x>0.),operator:f.filter(|x|*x>0.)});
  }
  if hours.len()!=87672{return Err(format!("unexpected grid length {}",hours.len()))}
  Ok(Self{start,hours})
 }
 pub fn origins(&self)->Vec<(usize,Split)>{
  let mut out=Vec::new();
  for i in HISTORY+LAG-1..self.hours.len().saturating_sub(HORIZON){
   let Some(split)=partition(self.start+i as i64*60)else{continue};
   if self.hours[i+1-LAG-HISTORY..=i-LAG].iter().chain(&self.hours[i+1..=i+HORIZON]).all(|h|h.demand.is_some()){out.push((i,split))}
  }out
 }
 pub fn verify_origins(&self,reader:impl BufRead)->Result<Vec<(usize,Split)>,String>{
  let origins=self.origins();let mut lines=reader.lines();
  if lines.next().ok_or("empty origins")?.map_err(|e|e.to_string())? !="origin_minute,split"{return Err("bad origin header".into())}
  for &(i,s) in &origins{
   let expected=format!("{},{}",self.start+i as i64*60,s.name());
   if lines.next().ok_or("short lock")?.map_err(|e|e.to_string())?!=expected{return Err(format!("cohort mismatch {expected}"))}
  }
  if lines.next().is_some(){return Err("extra locked origins".into())}Ok(origins)
 }
 pub fn history(&self,i:usize)->[f64;HISTORY]{std::array::from_fn(|j|self.hours[i+1-LAG-HISTORY+j].demand.unwrap())}
 pub fn target(&self,i:usize)->[f64;HORIZON]{std::array::from_fn(|j|self.hours[i+1+j].demand.unwrap())}
 pub fn daily(&self,i:usize)->[f64;HORIZON]{std::array::from_fn(|j|self.hours[daily_index(i,j+1)].demand.unwrap())}
 pub fn weekly(&self,i:usize)->[f64;HORIZON]{std::array::from_fn(|j|self.hours[weekly_index(i,j+1)].demand.unwrap())}
 pub fn operator(&self,i:usize)->[Option<f64>;HORIZON]{std::array::from_fn(|j|self.hours[i+1+j].operator)}
}
pub fn daily_index(i:usize,h:usize)->usize{assert!((1..=24).contains(&h));i+h-if h+LAG<=24{24}else{48}}
pub fn weekly_index(i:usize,h:usize)->usize{assert!((1..=24).contains(&h));i+h-168}
// Sunday=0; 2000-01-01 was Saturday. UTC calendar arithmetic independent of host TZ.
fn weekday(t:i64)->usize{(t.div_euclid(1440)+6).rem_euclid(7)as usize}
fn day(y:i64,m:usize,d:usize)->i64{date(&format!("{y:04}-{m:02}-{d:02} 00:00"))}
fn nth_weekday(y:i64,m:usize,w:usize,n:usize)->i64{let first=day(y,m,1);first+(((w+7-weekday(first))%7+7*(n-1))*1440)as i64}
fn dst(t:i64)->bool{
 let(y,_)=weather::year_start(t).unwrap();
 t>=nth_weekday(y,3,0,2)+8*60&&t<nth_weekday(y,11,0,1)+7*60
}
pub fn local_minute(t:i64)->i64{t-if dst(t){300}else{360}}
fn observed(t:i64)->i64{match weekday(t){6=>t-1440,0=>t+1440,_=>t}}
fn holiday(local:i64)->bool{
 let(y,_)=weather::year_start(local).unwrap();let d=local.div_euclid(1440)*1440;
 for yr in y-1..=y+1{
  let mut fixed=vec![day(yr,1,1),day(yr,7,4),day(yr,11,11),day(yr,12,25)];
  // Omit 2021 Juneteenth: not known in advance for the entire year.
  if yr>=2022{fixed.push(day(yr,6,19));}
  if fixed.iter().any(|&h|h==d||observed(h)==d){return true}
 }
 let last_may=day(y,6,1)-1440;let memorial=last_may-((weekday(last_may)+6)%7)as i64*1440;
 [nth_weekday(y,1,1,3),nth_weekday(y,2,1,3),memorial,nth_weekday(y,9,1,1),nth_weekday(y,10,1,2),nth_weekday(y,11,4,4)].contains(&d)
}
pub fn calendar(t:i64)->[f64;9]{
 let l=local_minute(t);let(y,y0)=weather::year_start(l).unwrap();
 let hour=l.rem_euclid(1440)as f64/60.;let w=weekday(l)as f64;
 let phase=(l-y0)as f64/(day(y+1,1,1)-y0)as f64;
 let p=|x:f64|x*std::f64::consts::TAU;
 [p(hour/24.).sin(),p(hour/24.).cos(),p(w/7.).sin(),p(w/7.).cos(),p(phase).sin(),p(phase).cos(),(w==0.||w==6.)as u8 as f64,dst(t)as u8 as f64,holiday(l)as u8 as f64]
}
fn calendar_key(t:i64)->(usize,usize,usize){
 let l=local_minute(t);let s=weather::format_minute(l).unwrap();
 (s[5..7].parse().unwrap(),weekday(l),(l.rem_euclid(1440)/60)as usize)
}
fn median(a:&mut[f64])->f64{a.sort_by(f64::total_cmp);let n=a.len();assert!(n>0);(a[(n-1)/2]+a[n/2])/2.}
pub struct Climatology{cells:BTreeMap<(usize,usize,usize),f64>,hours:[f64;24]}
impl Climatology{
 pub fn fit(grid:&Grid,cutoff:i64)->Self{
  let mut cells:BTreeMap<(usize,usize,usize),Vec<f64>>=BTreeMap::new();let mut hours:[Vec<f64>;24]=std::array::from_fn(|_|Vec::new());
  for(i,h)in grid.hours.iter().enumerate(){let t=grid.start+i as i64*60;if t>=cutoff{break}if let Some(v)=h.demand{let k=calendar_key(t);cells.entry(k).or_default().push(v);hours[k.2].push(v);}}
  Self{cells:cells.into_iter().map(|(k,mut v)|(k,median(&mut v))).collect(),hours:hours.map(|mut v|median(&mut v))}
 }
 pub fn predict(&self,t:i64)->[f64;24]{std::array::from_fn(|j|{let k=calendar_key(t+(j+1)as i64*60);self.cells.get(&k).copied().unwrap_or(self.hours[k.2])})}
}
#[derive(Clone,Copy,Default,Debug)]
pub struct Stats{pub n:usize,abs:f64,sq:f64,sum:f64,total:f64}
impl Stats{
 pub fn add(&mut self,y:f64,p:f64){assert!(y.is_finite()&&p.is_finite()&&y>0.);let e=p-y;self.n+=1;self.abs+=e.abs();self.sq+=e*e;self.sum+=e;self.total+=y;}
 pub fn metrics(&self)->[f64;4]{assert!(self.n>0);[self.abs/self.n as f64,(self.sq/self.n as f64).sqrt(),100.*self.abs/self.total,self.sum/self.n as f64]}
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn lag_bounds(){for h in 1..=24{let d=daily_index(1000,h);let w=weekly_index(1000,h);assert!((831..=998).contains(&d));assert!((831..=998).contains(&w));assert_eq!((1000+h-d)%24,0);assert_eq!(1000+h-w,168);}assert_eq!(daily_index(1000,22),998);assert_eq!(daily_index(1000,23),975);}
 #[test]fn clock(){assert_eq!(local_minute(date("2024-03-10 07:00")),date("2024-03-10 01:00"));assert_eq!(local_minute(date("2024-03-10 08:00")),date("2024-03-10 03:00"));assert_eq!(local_minute(date("2024-11-03 06:00")),local_minute(date("2024-11-03 07:00")));assert!(holiday(date("2024-07-04 00:00")));assert!(holiday(date("2021-12-31 00:00")));assert!(!holiday(date("2024-07-05 00:00")));}
 #[test]fn boundary(){let t=date("2022-01-01 00:00");assert_eq!(partition(t-60),Some(Split::Validation));assert_eq!(partition(t-120),None);assert_eq!(partition(t-1500),Some(Split::Train));}
 #[test]fn metric(){let mut m=Stats::default();m.add(100.,110.);m.add(200.,180.);let a=m.metrics();assert_eq!(a[0],15.);assert_eq!(a[2],10.);assert_eq!(a[3],-5.);}
}
