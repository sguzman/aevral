//! P05 corrected finite-temperature context availability gate against frozen P03 origins.
use aevral::{features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()<5{return Err("usage: c024_foundation_coverage ICAO year frozen-log annual-files...".into())}
 let id=&a[1];let year=&a[2];let fold=tournament::Fold::retrospective(year)?;
 if !["2025","2026"].contains(&year.as_str()){return Err("invalid year".into())}
 let (provider,policy)=match id.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed),"KLAX"=>("LAX",ConflictPolicy::LaxLive2026),"KORD"=>("ORD",ConflictPolicy::GlobalPilot),"KDEN"=>("DEN",ConflictPolicy::GlobalPilot),"KLGA"=>("LGA",ConflictPolicy::GlobalPilot),"KMIA"=>("MIA",ConflictPolicy::GlobalPilot),"KPHX"=>("PHX",ConflictPolicy::GlobalPilot),"PHNL"=>("PHNL",ConflictPolicy::GlobalPilot),_=>return Err("unknown station".into())};
 let paths:Vec<PathBuf>=a[4..].iter().map(PathBuf::from).collect();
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
 let possible=deploy::coverage(&data,fold.start,fold.end)?.possible;
 for h in [72usize,168]{
 let complete:Vec<_>=eval.iter().filter(|r|{let i=((r.input.origin-first)/60) as usize;i+1>=h&&data.bins[i+1-h..=i].iter().all(|b|b.as_ref().and_then(|v|v.temperature).is_some_and(f64::is_finite))}).map(|r|r.input.origin).collect();
 let mut pass=complete.len()*10>=possible*7;
 let y:i32=year.parse().map_err(|_|"year")?;
 for q in 0..4{let lo=weather::minute(&format!("{y}-{:02}-01 00:00",1+3*q))?;let hi=if q==3{fold.end}else{weather::minute(&format!("{y}-{:02}-01 00:00",4+3*q))?};let n=complete.iter().filter(|&&o|o+60>=lo&&o+60<hi).count();let p=((hi-lo)/60) as usize;pass&=n*2>=p;println!("quarter,{id},{year},{h},{},{n},{p}",q+1);}
 println!("coverage,{id},{year},{h},{},{},{possible},{}",eval.len(),complete.len(),if pass{"eligible"}else{"blocked"});
 for o in complete{println!("origin,{id},{year},{h},{o}");}
 }
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
