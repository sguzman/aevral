//! C025 streaming per-station atmospheric feature extraction. No labels or fitting.
use aevral::{c025_features::{self,Frame},weather};
use std::{collections::BTreeMap,io::{BufWriter,Write},path::PathBuf};
const VARS:[&str;6]=["temperature_2m","dew_point_temperature_2m","pressure_reduced_to_mean_sea_level","wind_u_10m","wind_v_10m","total_cloud_cover_atmosphere"];
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=4{return Err("usage: c025_grid_features station extracted-root output-dir".into())}
 let site=&a[1];if !["KSEA","KORD"].contains(&site.as_str()){return Err("station".into())}
 let root=PathBuf::from(&a[2]);let out=PathBuf::from(&a[3]);
 std::fs::create_dir_all(&out).map_err(|e|e.to_string())?;
 let read=|p:&str|std::fs::read_to_string(p).map_err(|e|e.to_string());
 let grid_epoch=weather::minute("2014-10-01 00:00")?;
 let manifest=read("campaigns/025-spatial-grid/S02-chunks.csv")?;
 let mut frames=BTreeMap::<i64,Frame>::new();let mut expected=54768i64;
 for line in manifest.lines().skip(1){
  let p:Vec<_>=line.split(',').collect();if p.len()!=8{return Err("manifest schema".into())}
  let lo=p[1].parse::<i64>().map_err(|e|e.to_string())?;let hi=p[2].parse::<i64>().map_err(|e|e.to_string())?;
  if lo!=expected||hi<=lo||hi-lo>2160{return Err("chunk interval".into())}expected=hi;
  let mut cubes=Vec::new();
  for v in VARS{let file=root.join(format!("chunk-{}/{}-{site}-chunk-{}.f32",p[0],v,p[0]));
   let bytes=std::fs::read(&file).map_err(|e|format!("{}: {e}",file.display()))?;
   cubes.push(c025_features::decode(&bytes,(hi-lo)as usize)?);
  }
  for i in 0..(hi-lo)as usize{
   let patches=std::array::from_fn(|j|&cubes[j][i*625..(i+1)*625]);
   let t=grid_epoch+(lo+i as i64)*60;
   if frames.insert(t,c025_features::frame(&patches)?).is_some(){return Err("duplicate frame".into())}
  }
 }
 if expected!=98640||frames.len()!=43872{return Err("frame coverage".into())}
 let mut w=BufWriter::new(std::fs::File::create(out.join("features.csv")).map_err(|e|e.to_string())?);
 write!(w,"station,partition,origin").map_err(|e|e.to_string())?;
 for j in 0..42{write!(w,",b{j:02}").map_err(|e|e.to_string())?;}
 for j in 0..100{write!(w,",c{j:02}").map_err(|e|e.to_string())?;}
 writeln!(w).map_err(|e|e.to_string())?;
 let mut counts=[0usize;3];let mut last=[-1i64;3];
 let origins=read("results/C025/s02/cohort/origins.csv")?;
 for l in origins.lines().skip(1){
  let p:Vec<_>=l.split(',').collect();if p.len()!=3{return Err("origin schema".into())}if p[0]!=site{continue}
  let k=match p[1]{"train"=>0,"2024"=>1,"2025"=>2,_=>return Err("partition".into())};
  let o=p[2].parse::<i64>().map_err(|e|e.to_string())?;
  if o<=last[k]{return Err("nonincreasing origin".into())}last[k]=o;
  let mut f=Vec::new();
  for lag in c025_features::LAGS{let t=o-lag*60;f.push((t,frames.get(&t).ok_or("missing lag frame")?.clone()));}
  let (b,c)=c025_features::features(o,&f.try_into().map_err(|_|"lag shape")?)?;
  write!(w,"{site},{},{o}",p[1]).map_err(|e|e.to_string())?;
  for v in b.iter().chain(c.iter()){if !v.is_finite(){return Err("nonfinite feature".into())}write!(w,",{v:.17}").map_err(|e|e.to_string())?;}
  writeln!(w).map_err(|e|e.to_string())?;counts[k]+=1;
 }
 w.flush().map_err(|e|e.to_string())?;
 let expected=if site=="KSEA"{[23139,7730,7998]}else{[24496,8177,7712]};
 if counts!=expected{return Err(format!("origin count {counts:?}"))}
 println!("pass,{site},{},{},{},142",counts[0],counts[1],counts[2]);
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
