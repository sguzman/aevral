//! Independent P03 assessment artifact scoring against frozen origin lists and persistence.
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
 let matrix=include_str!("../../campaigns/024-multicity-exotics/P03-assessment-matrix.csv");
 println!("station,year,seed,model,season,lead,n,mae,rmse,bias,relative_mae_persistence");
 for l in matrix.lines().skip(1){let p:Vec<_>=l.split(',').collect();if p[0]!=station||p[1]!=year||p[2]!=seed||p[5]=="budget-blocked"{continue}
  let model=p[3];let dir=root.join(format!("c024-assessment-{year}-{seed}-{station}-{model}/output"));
  let rows=read(&dir.join("predictions.csv"))?;
  let (m,b)=c024_score::paired(&rows,&base)?;
  let meta=fs::read_to_string(dir.join("metadata.txt")).map_err(|e|e.to_string())?;
  for field in [format!("station={station}"),format!("model={model}"),format!("seed={seed}"),format!("full_train={}",p[6]),format!("eval={}",p[7])]{if !meta.lines().any(|x|x==field){return Err(format!("metadata mismatch {model}: {field}"))}}
  let fit=fs::read_to_string(dir.join("fit-origins.txt")).map_err(|e|e.to_string())?;
  let fit=fit.lines().map(|v|v.parse::<i64>().map_err(|_|"invalid fit origin")).collect::<Result<Vec<_>,_>>()?;
  let cutoff=meta.lines().find_map(|l|l.strip_prefix("cutoff=")).ok_or("missing cutoff")?.parse::<i64>().map_err(|_|"invalid cutoff")?;
  if !frozen.lines().any(|l|l.starts_with(&format!("fold,{year},{cutoff},"))){return Err("cutoff mismatch".into())}
  let n=if model=="incumbent"{p[6].parse::<usize>().map_err(|_|"train count")?}else if model.starts_with("E08-"){32768}else if p[4]=="no-fit"{0}else{8192};
  if fit.len()!=n||fit.windows(2).any(|w|w[0]>=w[1])||fit.iter().any(|o|*o<0||o%60!=0||o.checked_add(1440).is_none_or(|end|end>=cutoff)){return Err(format!("invalid fit cohort {model}"))}
  if n==8192{let expected=frozen.lines().filter_map(|l|l.strip_prefix(&format!("selected,{station},"))).map(|v|v.parse::<i64>().map_err(|_|"invalid selected origin")).collect::<Result<Vec<_>,_>>()?;if fit!=expected{return Err("selected origins mismatch".into())}}
  for h in 0..25{println!("{station},{year},{seed},{model},ALL,{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/b[h].mae());}
  let mut a=[[Acc::default();25];4];
  for(r,b)in rows.iter().zip(&base){let s=season(r.origin+60*r.lead as i64)?;a[s][0].add(r,b);a[s][r.lead].add(r,b);}
  for(s,group)in a.iter().enumerate(){for(h,m)in group.iter().enumerate(){let name=["DJF","MAM","JJA","SON"][s];if m.n==0{println!("{station},{year},{seed},{model},{name},{h},0,,,,");continue}let n=m.n as f64;let ratio=if m.base>0.{format!("{:.12}",m.abs/m.base)}else{String::new()};println!("{station},{year},{seed},{model},{name},{h},{},{:.12},{:.12},{:.12},{ratio}",m.n,m.abs/n,(m.sq/n).sqrt(),m.bias/n);}}
 }Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn calendar_seasons(){for(m,k)in [(1,0),(3,1),(6,2),(9,3),(12,0)]{assert_eq!(season(weather::minute(&format!("2025-{m:02}-01 00:00")).unwrap()).unwrap(),k);}}}

