//! C026 target-blind station eligibility: export keys only, no fits or scores.
use aevral::{features::tournament::{deploy,station::ConflictPolicy},weather::{self,Station}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=8{return Err("usage: c026_station_keys station six annual files".into())}
 let site=&a[1];
 let (provider,policy)=match site.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed),"KORD"=>("ORD",ConflictPolicy::GlobalPilot),_=>return Err("station".into())};
 let paths:Vec<PathBuf>=a[2..].iter().map(PathBuf::from).collect();
 let first=weather::minute("2021-01-01 00:00")?+60;
 let end=weather::minute("2026-11-01 00:00")?;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{eprintln!("source,{site},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 println!("station,partition,origin_minutes_since_2000");
 for (part,lo,hi) in [("train","2021-05-01 00:00","2025-01-01 00:00"),("dev","2025-01-01 00:00","2026-01-01 00:00"),("assessment","2026-01-01 00:00","2026-11-01 00:00")]{
  let start=weather::minute(lo)?;let stop=weather::minute(hi)?;
  let mut count=0;
  for (i,_) in data.bins.iter().enumerate(){
   let o=first+i as i64*60;
   if o+60<start||o+1440>=stop||i+24>=data.bins.len(){continue}
   if data.origin(o).is_err(){continue}
   if !data.bins[i+1..=i+24].iter().enumerate().all(|(j,b)|{
    let t=o+60*(j+1) as i64;
    b.is_some_and(|r|r.minute>=t-59&&r.minute<=t&&r.temperature.is_some_and(|v|v.is_finite()))
   }){continue}
   println!("{site},{part},{o}");count+=1;
  }
  let expected=deploy::coverage(&data,start,stop)?.matched;
  if count!=expected||count==0{return Err(format!("coverage mismatch {part} {count} {expected}"))}
  eprintln!("coverage,{site},{part},{count}");
 }
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
