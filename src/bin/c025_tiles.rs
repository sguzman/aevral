//! No-fit S04 hourly tile artifact extractor.
use aevral::{c025_features,c025_tiles,weather};
use std::{io::{BufWriter,Write},path::PathBuf};
const VARS:[&str;6]=["temperature_2m","dew_point_temperature_2m","pressure_reduced_to_mean_sea_level","wind_u_10m","wind_v_10m","total_cloud_cover_atmosphere"];
fn run()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();if args.len()!=4{return Err("usage: c025_tiles station extracted-root output-dir".into())}
 let site=&args[1];if !["KSEA","KORD"].contains(&site.as_str()){return Err("station".into())}
 let root=PathBuf::from(&args[2]);let out=PathBuf::from(&args[3]);
 std::fs::create_dir_all(&out).map_err(|e|e.to_string())?;
 let manifest=std::fs::read_to_string("campaigns/025-spatial-grid/S02-chunks.csv").map_err(|e|e.to_string())?;
 let epoch=weather::minute("2014-10-01 00:00")?;
 let mut w=BufWriter::new(std::fs::File::create(out.join("tiles.bin")).map_err(|e|e.to_string())?);
 let mut expected=54768i64;let mut count=0usize;
 for l in manifest.lines().skip(1){
  let p:Vec<_>=l.split(',').collect();if p.len()!=8{return Err("chunk schema".into())}
  let lo=p[1].parse::<i64>().map_err(|e|e.to_string())?;let hi=p[2].parse::<i64>().map_err(|e|e.to_string())?;
  if lo!=expected||hi<=lo||hi-lo>2160{return Err("chunk interval".into())}expected=hi;
  let mut cubes=Vec::new();
  for v in VARS{let path=root.join(format!("chunk-{}/{}-{site}-chunk-{}.f32",p[0],v,p[0]));
   cubes.push(c025_features::decode(&std::fs::read(path).map_err(|e|e.to_string())?,(hi-lo) as usize)?);
  }
  for i in 0..(hi-lo) as usize{
   let p=std::array::from_fn(|j|&cubes[j][i*625..(i+1)*625]);
   let tiles=c025_tiles::tiles(&p)?;
   let timestamp=epoch+(lo+i as i64)*60;
   w.write_all(&timestamp.to_le_bytes()).map_err(|e|e.to_string())?;
   for v in tiles{w.write_all(&v.to_le_bytes()).map_err(|e|e.to_string())?;}count+=1;
  }
 }
 w.flush().map_err(|e|e.to_string())?;
 if expected!=98640||count!=43872{return Err("tile coverage".into())}
 let first=epoch+54768*60;
 let origins=std::fs::read_to_string("results/C025/s02/cohort/origins.csv").map_err(|e|e.to_string())?;
 let mut counts=[0usize;3];let mut last=[-1i64;3];
 for l in origins.lines().skip(1){let p:Vec<_>=l.split(',').collect();if p.len()!=3{return Err("origin schema".into())}if p[0]!=site{continue}
  let k=match p[1]{"train"=>0,"2024"=>1,"2025"=>2,_=>return Err("partition".into())};
  let o=p[2].parse::<i64>().map_err(|e|e.to_string())?;if o<=last[k]{return Err("origin order".into())}last[k]=o;
  c025_tiles::lag_indices(o,first,count)?;counts[k]+=1;
 }
 if counts!=if site=="KSEA"{[23139,7730,7998]}else{[24496,8177,7712]}{return Err("cohort count".into())}
 println!("pass,{site},hours={count},tile_values={},origin_counts={counts:?},first={first}",count*150);Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
