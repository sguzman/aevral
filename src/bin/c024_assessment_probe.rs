//! Real archive integration probe. No model fitting or assessment scoring.
use aevral::{c024_features::{self,Track,HistoryScales},features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::path::PathBuf;
fn run()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();
 if args.len()!=16{return Err("usage: c024_assessment_probe ICAO provider year 12 annual files".into())}
 let id=&args[1];let provider=&args[2];
 let policy=match (id.as_str(),provider.as_str()){
 ("KSEA","SEA")=>ConflictPolicy::LegacyExposed,("KLAX","LAX")=>ConflictPolicy::LaxLive2026,
 ("PHNL","PHNL")|("KPHX","PHX")|("KORD","ORD")|("WSSS","WSSS")|("NZAA","NZAA")|("KLGA","LGA")|("KMIA","MIA")|("KDEN","DEN")=>ConflictPolicy::GlobalPilot,
 _=>return Err("invalid station/provider".into())};
 let paths:Vec<PathBuf>=args[4..].iter().map(PathBuf::from).collect();
 let first=weather::minute("2015-01-01 00:00")?+60;
 let year=args[3].as_str();
 if !["2025","2026"].contains(&year){return Err("only frozen assessment years permitted".into())}
 let fold=tournament::Fold::retrospective(year)?;let cutoff=fold.start;let end=fold.end;
 // Load through the requested assessment fold only, even though every source fingerprint is checked.
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{println!("source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 let (train,a)=tournament::prepare_training(&data.bins,first,cutoff)?;
 let eval=deploy::evaluation(&data,cutoff,end,a)?;
 if train.len()<8192||eval.is_empty(){return Err("insufficient probe cohort".into())}
 let selected:Vec<_>=(0..8192).map(|i|train[i*(train.len()-1)/8191].input.origin).collect();
 if selected.windows(2).any(|p|p[0]>=p[1]){return Err("duplicate selected origin".into())}
 println!("cohort,{id},{},{},{}",train.len(),selected.len(),eval.len());
 println!("fold,{year},{cutoff},{end}");
 println!("a_scales,{:?}",a.values());
 for r in &eval{println!("eval_origin,{id},{}",r.input.origin);}
 for o in &selected{println!("selected,{id},{o}");}
 let b=HistoryScales::fit(&data,&data.station,Track::B,cutoff,&selected)?;
 let c=HistoryScales::fit(&data,&data.station,Track::C,cutoff,&selected)?;
 for (name,s) in [("B",&b),("C",&c)]{for (j,m) in s.moments.iter().enumerate(){println!("scale,{id},{name},{j},{},{:.17},{:.17}",m.n,m.mean,m.sd());}}
 let mut missing=[[0usize;5];2];
 for r in &eval{
   let o=r.input.origin;
   let x=c024_features::encode_a(&data,&data.station,o,a)?;
   if x.as_slice()!=r.input.x.as_slice(){return Err("A encoding parity failure".into())}
   let raw_b=c024_features::history(&data,&data.station,o,Track::B)?;
   let raw_c=c024_features::history(&data,&data.station,o,Track::C)?;
   if raw_b.as_slice()!=&raw_c[96..]{return Err("history suffix mismatch".into())}
   for (k,(s,t)) in [(&b,Track::B),(&c,Track::C)].into_iter().enumerate(){
     let x=s.encode(&data,o)?;
     if x.len()!=t.width(){return Err("bad feature dimension".into())}
     for h in x[..x.len()-4].chunks_exact(10){for j in 0..5{
       if h[5+j]==0.{if h[j]!=0.{return Err("nonzero missing value".into())}missing[k][j]+=1;}
       else if h[5+j]!=1.{return Err("invalid mask".into())}
     }}
   }
 }
 for (k,t) in [Track::B,Track::C].into_iter().enumerate(){for j in 0..5{println!("mask,{id},{t:?},{j},{},{}",missing[k][j],eval.len()*t.hours());}}
 println!("pass,{id}");
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
