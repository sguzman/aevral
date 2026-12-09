//! C026 frozen station-only controls, assessment only; no training.
use aevral::{c025_model,features::tournament::{self,deploy,station::ConflictPolicy,OriginScales,Predictor},weather::{self,Station}};
use std::{io::{BufWriter,Write},path::{Path,PathBuf}};
fn read(p:&Path)->Result<String,String>{std::fs::read_to_string(p).map_err(|e|e.to_string())}
fn scales(p:&Path)->Result<OriginScales,String>{
 let s=read(&p.join("scales.csv"))?;let mut l=s.lines();let mut v=l.next().ok_or("scale row")?.split(',');
 if v.next()!=Some("station_scales")||l.next().is_some(){return Err("scale schema".into())}
 let a=v.map(|x|x.parse::<f64>().map_err(|e|e.to_string())).collect::<Result<Vec<_>,_>>()?;
 OriginScales::from_values(a.try_into().map_err(|_|"scale length")?)
}
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=11{return Err("usage: c026_assess_controls site incumbent_dir ridge_dir output six_station_files".into())}
 let site=&a[1];let (provider,policy,train)=match site.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed,23139),"KORD"=>("ORD",ConflictPolicy::GlobalPilot,24496),_=>return Err("site".into())};
 let inc=Path::new(&a[2]);let ridge=Path::new(&a[3]);
 let si=scales(inc)?;let sr=scales(ridge)?;
 if read(&inc.join("fit-success.txt"))?.trim()!=format!("{site},incumbent,A,6744,{train}")||read(&ridge.join("fit-success.txt"))?.trim()!=format!("{site},ridge,A,1944,{train}"){return Err("frozen model identity".into())}
 let iv=si.values();let rv=sr.values();
 let ib=std::fs::read(inc.join("model.bin")).map_err(|e|e.to_string())?;
 let m=tournament::Incumbent::from_model_bytes(&ib,iv[0],iv[1])?;
 let rb=std::fs::read(ridge.join("model.bin")).map_err(|e|e.to_string())?;
 if rb.len()!=1944*8{return Err("ridge shape".into())}
 let w:Vec<_>=rb.chunks_exact(8).map(|b|f64::from_le_bytes(b.try_into().unwrap())).collect();
 if w.iter().any(|x|!x.is_finite()){return Err("ridge finite".into())}
 let paths:Vec<PathBuf>=a[5..].iter().map(PathBuf::from).collect();
 let first=weather::minute("2021-01-01 00:00")?+60;
 let start=weather::minute("2026-01-01 00:00")?;
 let end=weather::minute("2026-11-01 00:00")?;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 for h in hashes{eprintln!("source,{site},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
 let rows=deploy::evaluation(&data,start,end,si)?;
 let mut out=BufWriter::new(std::fs::File::create(&a[4]).map_err(|e|e.to_string())?);
 writeln!(out,"station,origin,horizon,target_c,last_c,daily_c,incumbent_c,ridge_c").map_err(|e|e.to_string())?;
 for r in &rows{
  let o=r.input.origin;let x=sr.encode(&data.origin(o)?)?;
  let p=m.predict(&r.input);let q=c025_model::ridge_predict(&w,&x.x);
  let i=((o-first)/60) as usize;
  let last=data.bins[i].and_then(|b|b.temperature).ok_or("last observation")?;
  for j in 0..24{
   let daily=data.bins[i+j+1-24].and_then(|b|b.temperature).ok_or("daily observation")?;
   let target=r.target[j];let ridge_c=q[j]*rv[1]+rv[0];
   if [target,last,daily,p[j],ridge_c].iter().any(|v|!v.is_finite()){return Err("nonfinite".into())}
   writeln!(out,"{site},{o},{},{target:.17},{last:.17},{daily:.17},{:.17},{ridge_c:.17}",j+1,p[j]).map_err(|e|e.to_string())?;
  }
 }
 out.flush().map_err(|e|e.to_string())?;
 eprintln!("coverage,{site},assessment,{}",rows.len());
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
