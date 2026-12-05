//! P04 synchronized coverage gate, no fitting or forecast scoring.
use aevral::{features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=7{return Err("usage: c024_spatial_probe anchor year anchor-directory neighbor-root anchor-provider filename-prefix".into())}
 let id=&a[1];let year=&a[2];let fold=tournament::Fold::retrospective(year)?;
 if !["2024","2025"].contains(&year.as_str()){return Err("invalid fold".into())}
 let neighbors=match id.as_str(){"KSEA"=>["TIW","PWT","TCM","PLU"],"KORD"=>["PWK","MDW","DPA","LOT"],_=>return Err("invalid anchor".into())};
 let first=weather::minute("2015-01-01 00:00")?+60;
 let load=|provider:&str,dir:&str,prefix:&str,policy| {
  let paths:Vec<PathBuf>=(2015..=2025).map(|y|PathBuf::from(dir).join(format!("{prefix}-{y}.csv"))).collect();
  deploy::load_verified(Station::new(provider)?,&paths,first,fold.end-60,policy)
 };
 let (anchor,hashes)=load(&a[5],&a[3],&a[6],if id=="KSEA"{ConflictPolicy::LegacyExposed}else{ConflictPolicy::GlobalPilot})?;
 for h in hashes{println!("source,{id},{},{:?}",h.name,h.sha256);}
 let mut others=Vec::new();
 for p in neighbors{let (d,h)=load(p,&format!("{}/K{p}",a[4]),p,ConflictPolicy::GlobalPilot)?;for x in h{println!("source,K{p},{},{:?}",x.name,x.sha256);}others.push(d);}
 let (train,scales)=tournament::prepare_training(&anchor.bins,first,fold.start)?;
 let eval=deploy::evaluation(&anchor,fold.start,fold.end,scales)?;
 let complete=|o:i64|others.iter().all(|d|d.origin(o).is_ok());
 let tr:Vec<_>=train.iter().filter(|r|complete(r.input.origin)).map(|r|r.input.origin).collect();
 let ev:Vec<_>=eval.iter().filter(|r|complete(r.input.origin)).map(|r|r.input.origin).collect();
 let possible=deploy::coverage(&anchor,fold.start,fold.end)?.possible;
 println!("cohort,{id},{year},{},{},{},{},{}",train.len(),tr.len(),eval.len(),ev.len(),possible);
 let mut pass=tr.len()>=40000&&ev.len()*10>=possible*7;
 let y:i32=year.parse().map_err(|_|"invalid year")?;
 for q in 0..4{let m=1+q*3;let lo=weather::minute(&format!("{y}-{m:02}-01 00:00"))?;let hi=if q==3{fold.end}else{weather::minute(&format!("{y}-{:02}-01 00:00",m+3))?};let n=ev.iter().filter(|&&o|o+60>=lo&&o+60<hi).count();let p=((hi-lo)/60) as usize;println!("quarter,{id},{year},{},{n},{p}",q+1);pass&=n*2>=p;}
 for (p,d) in neighbors.iter().zip(&others){println!("neighbor,{id},{year},{p},{},{}",train.iter().filter(|r|d.origin(r.input.origin).is_ok()).count(),eval.iter().filter(|r|d.origin(r.input.origin).is_ok()).count());}
 for o in tr{println!("train_origin,{id},{year},{o}");}
 for o in ev{println!("eval_origin,{id},{year},{o}");}
 println!("eligibility,{id},{year},{}",if pass{"pass"}else{"blocked"});
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
