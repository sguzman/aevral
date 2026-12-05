//! Independent P07 ensemble point scoring against frozen origin lists and persistence.
use aevral::{c024_score::{self,Row},weather};
use std::{fs::{self,File},io::BufReader,path::Path};
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
#[derive(Clone,Copy,Default)]struct Acc{n:usize,abs:f64,sq:f64,bias:f64,base:f64}
impl Acc{fn add(&mut self,r:&Row,b:&Row){let e=r.prediction-r.target;self.n+=1;self.abs+=e.abs();self.sq+=e*e;self.bias+=e;self.base+=(b.prediction-b.target).abs();}}
fn season(t:i64)->Result<usize,String>{let s=weather::format_minute(t)?;match s.get(5..7).ok_or("invalid date")?{"12"|"01"|"02"=>Ok(0),"03"|"04"|"05"=>Ok(1),"06"|"07"|"08"=>Ok(2),"09"|"10"|"11"=>Ok(3),_=>Err("invalid month".into())}}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=6{return Err("usage: c024_assessment_audit extracted-root station year frozen-log seed".into())}
 let root=Path::new(&a[1]);let station=&a[2];let year=&a[3];let seed=&a[5];if !["2025","2026"].contains(&year.as_str())||!["42","123"].contains(&seed.as_str()){return Err("invalid assessment fold or seed".into())}
 let frozen=fs::read_to_string(&a[4]).map_err(|e|e.to_string())?;
 let origins=frozen.lines().filter_map(|l|l.strip_prefix(&format!("eval_origin,{station},"))).map(|v|v.parse::<i64>().map_err(|_|"invalid frozen origin")).collect::<Result<Vec<_>,_>>()?;
 let base=read(&root.join(format!("c024-assessment-{year}-42-{station}-persistence/output/predictions.csv")))?;
 if base.len()!=origins.len()*24||base.chunks_exact(24).map(|r|r[0].origin).ne(origins.iter().copied()){return Err("frozen evaluation origin mismatch".into())}
 let recipes=["E08","P13","E08-plus-MC-C","E08-plus-PT-C","E08-plus-MB-C","E08-plus-SD-C","E08-plus-MM-C","E08-plus-TM-B","stack-global","stack-lead","stack-spread-season","stack-city-shrinkage"];
 println!("station,year,seed,model,season,lead,n,mae,rmse,bias,relative_mae_persistence");
 for model in recipes{let dir=root.join(format!("c024-assessment-{year}-{seed}-{station}-{model}/output"));
  let rows=read(&dir.join("predictions.csv"))?;
  let (m,b)=c024_score::paired(&rows,&base)?;
  for h in 0..25{println!("{station},{year},{seed},{model},ALL,{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/b[h].mae());}
  let mut a=[[Acc::default();25];4];
  for(r,b)in rows.iter().zip(&base){let s=season(r.origin+60*r.lead as i64)?;a[s][0].add(r,b);a[s][r.lead].add(r,b);}
  for(s,group)in a.iter().enumerate(){for(h,m)in group.iter().enumerate(){let name=["DJF","MAM","JJA","SON"][s];if m.n==0{println!("{station},{year},{seed},{model},{name},{h},0,,,,");continue}let n=m.n as f64;let ratio=if m.base>0.{format!("{:.12}",m.abs/m.base)}else{String::new()};println!("{station},{year},{seed},{model},{name},{h},{},{:.12},{:.12},{:.12},{ratio}",m.n,m.abs/n,(m.sq/n).sqrt(),m.bias/n);}}
 }Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn calendar_seasons(){for(m,k)in [(1,0),(3,1),(6,2),(9,3),(12,0)]{assert_eq!(season(weather::minute(&format!("2025-{m:02}-01 00:00")).unwrap()).unwrap(),k);}}}

