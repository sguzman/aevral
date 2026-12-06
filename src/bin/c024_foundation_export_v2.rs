//! P05 frozen historical context export for isolated native inference.
use aevral::{features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()<7{return Err("usage: c024_foundation_export ICAO year frozen-log history frozen-origin-csv annual-files...".into())}
 let id=&a[1];let year=&a[2];let fold=tournament::Fold::retrospective(year)?;
 if !["2025","2026"].contains(&year.as_str()){return Err("invalid year".into())}
 let (provider,policy)=match id.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed),"KLAX"=>("LAX",ConflictPolicy::LaxLive2026),"KORD"=>("ORD",ConflictPolicy::GlobalPilot),"KDEN"=>("DEN",ConflictPolicy::GlobalPilot),"KLGA"=>("LGA",ConflictPolicy::GlobalPilot),"KMIA"=>("MIA",ConflictPolicy::GlobalPilot),"KPHX"=>("PHX",ConflictPolicy::GlobalPilot),"PHNL"=>("PHNL",ConflictPolicy::GlobalPilot),_=>return Err("unknown station".into())};
 let paths:Vec<PathBuf>=a[6..].iter().map(PathBuf::from).collect();
 let first=weather::minute("2015-01-01 00:00")?+60;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,fold.end-60,policy)?;
 let frozen=std::fs::read_to_string(&a[3]).map_err(|e|e.to_string())?;
 let source:Vec<_>=hashes.iter().map(|h|format!("source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>())).collect();
 if source.iter().map(String::as_str).collect::<Vec<_>>()!=frozen.lines().filter(|l|l.starts_with("source,")).collect::<Vec<_>>(){return Err("source fingerprint mismatch".into())}
 let (_,scales)=tournament::prepare_training(&data.bins,first,fold.start)?;
 let eval=deploy::evaluation(&data,fold.start,fold.end,scales)?;
 let expected:Vec<_>=frozen.lines().filter(|l|l.starts_with("eval_origin,")).collect();
 let actual:Vec<_>=eval.iter().map(|r|format!("eval_origin,{id},{}",r.input.origin)).collect();
 if actual.iter().map(String::as_str).collect::<Vec<_>>()!=expected{return Err("frozen cohort mismatch".into())}
 let h:usize=a[4].parse().map_err(|_|"invalid history")?;
 if ![72,168].contains(&h){return Err("invalid history".into())}
 let locked=std::fs::read_to_string(&a[5]).map_err(|e|e.to_string())?;
 let mut actual=String::new();
 use std::io::Write;
 let stdout=std::io::stdout();let mut w=std::io::BufWriter::new(stdout.lock());
 for r in &eval{
  let i=((r.input.origin-first)/60) as usize;
  if i+1<h||!data.bins[i+1-h..=i].iter().all(|b|b.as_ref().and_then(|v|v.temperature).is_some_and(f64::is_finite)){continue}
  actual.push_str(&format!("origin,{id},{year},{h},{}\n",r.input.origin));
  write!(w,"{}",r.input.origin).map_err(|e|e.to_string())?;
  for b in &data.bins[i+1-h..=i]{write!(w,",{}",b.as_ref().and_then(|v|v.temperature).filter(|v|v.is_finite()).ok_or("missing or nonfinite locked context temperature")?).map_err(|e|e.to_string())?;}
  for t in r.target{write!(w,",{t}").map_err(|e|e.to_string())?;}
  writeln!(w).map_err(|e|e.to_string())?;
 }
 if actual!=locked{return Err("exact context origin mismatch".into())}
 w.flush().map_err(|e|e.to_string())?;
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
