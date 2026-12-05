//! C024 chronological P13 calibration using the original frozen tree adapter.
use aevral::{c024_score::{self,Row},features::tournament::p13::{CalibrationOrigin,P13},weather};
use std::{fs::{self,File},io::BufReader,path::Path};
const MEMBERS:[&str;4]=["incumbent","E08-L","E08-R","E08-M"];
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn join(all:&[Vec<Row>],start:i64,end:i64,cutoff:i64)->Result<Vec<CalibrationOrigin>,String>{
 if all.len()!=4{return Err("four members required".into())}
 for a in &all[1..]{c024_score::paired(&all[0],a)?;}
 let mut rows=Vec::new();
 for (i,g) in all[0].chunks_exact(24).enumerate(){
  let origin=g[0].origin;
  if origin<start-60||origin+1440>=end||origin+1440>=cutoff{return Err("noncausal calibration origin".into())}
  rows.push(CalibrationOrigin{origin,fit_cutoff:start,target:std::array::from_fn(|h|g[h].target),members:std::array::from_fn(|k|std::array::from_fn(|h|all[k][i*24+h].prediction))});
 }Ok(rows)
}
fn save(rows:&[CalibrationOrigin],cutoff:i64,out:&Path,station:&str,year:i64)->Result<(),String>{
 let start=std::time::Instant::now();
 let m=P13::fit(rows,cutoff)?;let seconds=start.elapsed().as_secs_f64();
 let bytes=m.model_bytes()?;let reload=P13::from_model_bytes(&bytes)?;
 if reload.model_bytes()?!=bytes{return Err("P13 canonical reload mismatch".into())}
 for r in rows{let a=m.support(&r.members)?;let b=reload.support(&r.members)?;if a.iter().flatten().map(|x|x.to_bits()).ne(b.iter().flatten().map(|x|x.to_bits())){return Err("P13 prediction reload mismatch".into())}}
 fs::create_dir_all(out).map_err(|e|e.to_string())?;
 fs::write(out.join("model.bin"),&bytes).map_err(|e|e.to_string())?;
 fs::write(out.join("metadata.txt"),format!("station={station}\nassessment_year={year}\ncutoff={cutoff}\norigins={}\nrows={}\nmodel_bytes={}\nfit_seconds={seconds:.9}\n",rows.len(),rows.len()*24,bytes.len())).map_err(|e|e.to_string())?;
 let mut registry=String::from("origin,fit_cutoff\n");for r in rows{registry.push_str(&format!("{},{}\n",r.origin,r.fit_cutoff));}
 fs::write(out.join("calibration-origins.csv"),registry).map_err(|e|e.to_string())?;Ok(())
}
fn run(root:&Path,station:&str,year:i64,out:&Path)->Result<(),String>{
 if ![2025,2026].contains(&year)||!["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"].contains(&station){return Err("invalid site or cutoff".into())}
 let cutoff=weather::minute(&format!("{year}-01-01 00:00"))?;let mut rows=Vec::new();
 for y in 2023..year{
  let start=weather::minute(&format!("{y}-01-01 00:00"))?;let end=weather::minute(&format!("{}-01-01 00:00",y+1))?;
  let all=MEMBERS.iter().map(|m|read(&root.join(format!("c024-oof-{y}-{station}-{m}/output/predictions.csv")))).collect::<Result<Vec<_>,_>>()?;
  rows.extend(join(&all,start,end,cutoff)?);
 }
 save(&rows,cutoff,out,station,year)
}
fn probe(out:&Path)->Result<(),String>{
 let start=weather::minute("2024-01-01 00:00")?;let cutoff=weather::minute("2025-01-01 00:00")?;
 let rows:Vec<_>=(0..2048).map(|i|CalibrationOrigin{origin:start+60*i,fit_cutoff:start,target:std::array::from_fn(|h|15.+8.*((i+h as i64)as f64*0.017).sin()),members:std::array::from_fn(|k|std::array::from_fn(|h|15.+8.*((i+h as i64)as f64*0.017).sin()+((i as f64)*0.013+k as f64).cos()))}).collect();
 save(&rows,cutoff,out,"synthetic",2025)
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();if a.len()==3&&a[1]=="--probe"{return probe(Path::new(&a[2]))}if a.len()!=5{return Err("usage: c024_p13_fit extracted-root station assessment-year output-dir".into())}run(Path::new(&a[1]),&a[2],a[3].parse().map_err(|_|"invalid year")?,Path::new(&a[4]))}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn join_and_cutoff(){
  let start=weather::minute("2024-01-01 00:00").unwrap();let end=start+2880;
  let a:Vec<Vec<Row>>=(0..4).map(|k|(1..=24).map(|h|Row{origin:start,lead:h,target:h as f64,prediction:k as f64}).collect()).collect();
  let r=join(&a,start,end,end).unwrap();assert_eq!(r.len(),1);assert_eq!(r[0].members[3],[3.;24]);assert!(join(&a,start,end,start+1440).is_err());
 }
}
