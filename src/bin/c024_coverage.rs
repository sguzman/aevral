//! No-fit coverage audit of explicitly verified C024 annual source files.
use aevral::{weather::{self,Station},features::tournament::{deploy,station::ConflictPolicy}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();
 if args.len()!=15{return Err("usage: c024_coverage ICAO provider 12 annual files".into())}
 let id=&args[1];let provider=&args[2];
 let policy=match (id.as_str(),provider.as_str()){
 ("KSEA","SEA")=>ConflictPolicy::LegacyExposed,
 ("KLAX","LAX")=>ConflictPolicy::LaxLive2026,
 ("PHNL","PHNL")|("KPHX","PHX")|("KORD","ORD")|("WSSS","WSSS")|("NZAA","NZAA")|("KLGA","LGA")|("KMIA","MIA")|("KDEN","DEN")=>ConflictPolicy::GlobalPilot,
 _=>return Err("invalid station/provider".into())};
 let paths:Vec<PathBuf>=args[3..].iter().map(PathBuf::from).collect();
 let minute=|s:&str|weather::minute(s);
 let first=minute("2015-01-01 00:00")?+60;
 let end=minute("2026-11-01 00:00")?;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{println!("source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 for t in &data.quarantined{println!("conflict,{id},{}",weather::format_minute(*t)?);}
 for y in 2022..=2026{
   let start=minute(&format!("{y}-01-01 00:00"))?;
   let stop=if y==2026{end}else{minute(&format!("{}-01-01 00:00",y+1))?};
   let tr=deploy::coverage(&data,first,start)?;
   let ev=deploy::coverage(&data,start,stop)?;
   let mut eligible=tr.matched>=40000 && ev.matched*100>=70*ev.possible;
   println!("fold,{id},{y},{},{},{},{},{},{}",tr.possible,tr.temperature_complete,tr.matched,ev.possible,ev.temperature_complete,ev.matched);
   for q in 0..4{
     let a=minute(&format!("{y}-{:02}-01 00:00",1+3*q))?;
     let b=if q==3{stop}else{minute(&format!("{y}-{:02}-01 00:00",4+3*q))?};
     let c=deploy::coverage(&data,a,b)?;
     eligible &= c.possible>0 && c.matched*2>=c.possible;
     println!("quarter,{id},{y},{},{},{},{}",q+1,c.possible,c.temperature_complete,c.matched);
   }
   println!("eligibility,{id},{y},{}",if eligible{"pass"}else{"fail"});
 }
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
