//! Export exact pre-assessment station observations on frozen C026 keys.
use aevral::{features::tournament::{deploy,station::ConflictPolicy},weather::{self,Station}};
use std::{io::{BufWriter,Write},path::PathBuf,collections::BTreeSet};
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=9{return Err("usage: c026_residual_station site station_keys.csv five_station_files output.csv".into())}
 let site=&a[1];let(provider,policy,expected)=match site.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed,[28580,7998]),"KORD"=>("ORD",ConflictPolicy::GlobalPilot,[30342,7712]),_=>return Err("site".into())};
 let first=weather::minute("2021-01-01 00:00")?+60;
 let train_start=weather::minute("2021-05-01 00:00")?;
 let cutoff=weather::minute("2025-01-01 00:00")?;
 let end=weather::minute("2026-01-01 00:00")?;
 let paths:Vec<PathBuf>=a[3..8].iter().map(PathBuf::from).collect();
 let(data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{eprintln!("source,{site},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 let keys=std::fs::read_to_string(&a[2]).map_err(|e|e.to_string())?;
 let mut lines=keys.lines();
 if lines.next()!=Some("station,partition,origin_minutes_since_2000"){return Err("keys header".into())}
 let mut seen=BTreeSet::new();let mut counts=[0usize;2];
 let mut out=BufWriter::new(std::fs::File::create(&a[8]).map_err(|e|e.to_string())?);
 writeln!(out,"station,partition,origin,horizon,last_c,target_c").map_err(|e|e.to_string())?;
 for line in lines{
  let v:Vec<_>=line.split(',').collect();if v.len()!=3||v[0]!=site{return Err("key schema".into())}
  let (part,lo,hi)=match v[1]{"train"=>(0,train_start,cutoff),"dev"=>(1,cutoff,end),"assessment"=>continue,_=>return Err("partition".into())};
  let o=v[2].parse::<i64>().map_err(|e|e.to_string())?;
  if o<first||o%60!=0||o+60<lo||o+1440>=hi||!seen.insert(o){return Err("invalid key".into())}
  data.origin(o)?;
  let i=((o-first)/60) as usize;
  let last=data.bins.get(i).copied().flatten().and_then(|b|b.temperature).ok_or("last observation")?;
  if !last.is_finite(){return Err("nonfinite last".into())}
  for h in 1..=24{
   let t=o+60*h as i64;
   let b=data.bins.get(i+h).copied().flatten().ok_or("target bin")?;
   let y=b.temperature.ok_or("target temperature")?;
   if b.minute<t-59||b.minute>t||!y.is_finite(){return Err("invalid target".into())}
   writeln!(out,"{site},{},{o},{h},{last:.17},{y:.17}",v[1]).map_err(|e|e.to_string())?;
  }
  counts[part]+=1;
 }
 if counts!=expected{return Err(format!("coverage {counts:?} != {expected:?}"))}
 out.flush().map_err(|e|e.to_string())?;
 eprintln!("coverage,{site},train,{}\ncoverage,{site},dev,{}",counts[0],counts[1]);Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
