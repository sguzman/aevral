//! C025 station/grid common-origin coverage; no fit or score.
use aevral::{features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::{collections::BTreeMap,path::PathBuf};
fn run()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();
 if args.len()!=8{return Err("usage: c025_cohort station provider five annual files".into())}
 let id=&args[1];let provider=&args[2];
 let policy=match (id.as_str(),provider.as_str()){("KSEA","SEA")=>ConflictPolicy::LegacyExposed,("KORD","ORD")=>ConflictPolicy::GlobalPilot,_=>return Err("invalid station".into())};
 let paths:Vec<PathBuf>=args[3..].iter().map(PathBuf::from).collect();
 let start=weather::minute("2021-01-01 00:00")?;
 let cutoff=weather::minute("2024-01-01 00:00")?;
 let end=weather::minute("2026-01-01 00:00")?;
 let grid_epoch=weather::minute("2014-10-01 00:00")?;
 let first=start+60;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{println!("source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 let input=std::fs::read_to_string("results/C025/s02/audit/hourly-coverage.csv").map_err(|e|e.to_string())?;
 let mut coverage=BTreeMap::new();
 for l in input.lines().skip(1){let p:Vec<_>=l.split(',').collect();if p.len()!=5{return Err("coverage schema".into())}if p[0]!=id{continue}let index:i64=p[1].parse::<i64>().map_err(|e|e.to_string())?;if coverage.insert(index,p[2..].iter().all(|x|*x=="1")).is_some(){return Err("duplicate coverage".into())}}
 if coverage.len()!=43872{return Err("coverage count".into())}
 let eligible=|o:i64| [6,12,24,48].into_iter().all(|lag|{let t=o-lag*60; t<o&&(t-grid_epoch)%60==0&&coverage.get(&((t-grid_epoch)/60))==Some(&true)});
 let (train,scales)=tournament::prepare_training(&data.bins,first,cutoff)?;
 let common=train.iter().filter(|r|eligible(r.input.origin)).count();
 println!("cohort,{id},train,{},{common},{}",train.len(),(cutoff-start)/60);
 if common<10000{return Err("training gate blocked".into())}
 for r in &train{if eligible(r.input.origin){println!("origin,{id},train,{}",r.input.origin);}}
 for year in ["2024","2025"] {
 let f=tournament::Fold::retrospective(year)?;
 let ev=deploy::evaluation(&data,f.start,f.end,scales)?;
 let possible=deploy::coverage(&data,f.start,f.end)?.possible;
 let count=ev.iter().filter(|r|eligible(r.input.origin)).count();
 println!("cohort,{id},{year},{},{count},{possible}",ev.len());
 if count*10<ev.len()*7{return Err("assessment coverage blocked".into())}
 for q in 0..4{let m=1+q*3;let lo=weather::minute(&format!("{year}-{m:02}-01 00:00"))?;let hi=if q==3{f.end}else{weather::minute(&format!("{year}-{:02}-01 00:00",m+3))?};let n=ev.iter().filter(|r|r.input.origin+60>=lo&&r.input.origin+60<hi).count();let c=ev.iter().filter(|r|r.input.origin+60>=lo&&r.input.origin+60<hi&&eligible(r.input.origin)).count();println!("quarter,{id},{year},{},{n},{c},{}",q+1,(hi-lo)/60);if n==0||c*2<n{return Err("quarter coverage blocked".into())}}
 for r in ev{if eligible(r.input.origin){println!("origin,{id},{year},{}",r.input.origin);}}
 }
 println!("pass,{id}");Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
