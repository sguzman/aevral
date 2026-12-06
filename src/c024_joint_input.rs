//! P08 input adapter: immutable aligned OOF and assessment members.
use crate::{c024_joint::{AnalogFeatures,Vector,H,N},c024_score::{self,Row},features::tournament::{Fold,p13::P13},weather};
use std::{fs::{self,File},io::BufReader,path::Path};
pub const MEMBERS:[&str;4]=["incumbent","E08-L","E08-R","E08-M"];
pub struct Issued{pub origin:i64,pub members:[Vector;4],pub target:Vector,pub features:AnalogFeatures,pub residual:Vector}
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|format!("{}: {e}",p.display()))?))}
pub fn load(root:&Path,id:&str,year:&str)->Result<Vec<Issued>,String>{
 let fold=Fold::retrospective(year)?;
 let prefix=if year=="2023"||year=="2024"{format!("c024-oof-{year}-{id}")}else{format!("c024-assessment-{year}-42-{id}")};
 let all=MEMBERS.iter().map(|m|read(&root.join(format!("{prefix}-{m}/output/predictions.csv")))).collect::<Result<Vec<_>,_>>()?;
 for a in &all[1..]{c024_score::paired(&all[0],a)?;}
 let mut out=Vec::new();
 for k in (0..all[0].len()).step_by(H){
 let origin=all[0][k].origin;if origin<fold.start-60||origin+1440>=fold.end{return Err("origin outside frozen fold".into())}
 let members:[Vector;4]=std::array::from_fn(|j|std::array::from_fn(|h|all[j][k+h].prediction));
 let target=std::array::from_fn(|h|all[0][k+h].target);
 let center:Vector=std::array::from_fn(|h|(0..4).map(|j|members[j][h]).sum::<f64>()/4.);
 let spread:Vector=std::array::from_fn(|h|members.iter().map(|v|v[h]).fold(f64::NEG_INFINITY,f64::max)-members.iter().map(|v|v[h]).fold(f64::INFINITY,f64::min));
 let day=(origin as f64/1440.).rem_euclid(365.2425)*std::f64::consts::TAU/365.2425;
 let hour=(origin as f64/60.).rem_euclid(24.)*std::f64::consts::TAU/24.;
 let calendar=[day.sin(),day.cos(),hour.sin(),hour.cos()];
 let features=std::array::from_fn(|h|if h<H{center[h]}else if h<2*H{spread[h-H]}else{calendar[h-2*H]});
 let residual=std::array::from_fn(|h|target[h]-center[h]);
 out.push(Issued{origin,members,target,features,residual});
 }Ok(out)
}
pub fn calibration(root:&Path,id:&str,year:&str)->Result<Vec<Issued>,String>{
 let y=year.parse::<i32>().map_err(|_|"bad year")?;if ![2025,2026].contains(&y){return Err("bad assessment year".into())}
 let mut out=Vec::new();for prior in 2023..y{out.extend(load(root,id,&prior.to_string())?);}
 let cutoff=weather::minute(&format!("{y}-01-01 00:00"))?;
 if out.windows(2).any(|w|w[0].origin>=w[1].origin)||out.iter().any(|r|r.origin+1440>=cutoff){return Err("noncausal prior cohort".into())}Ok(out)
}
pub fn model(cal:&Path,id:&str,year:&str)->Result<P13,String>{
 let fold=Fold::retrospective(year)?;
 let dir=cal.join(format!("p13-{year}/{id}/output"));
 let meta=fs::read_to_string(dir.join("metadata.txt")).map_err(|e|e.to_string())?;
 for field in [format!("station={id}"),format!("assessment_year={year}"),format!("cutoff={}",fold.start)]{if !meta.lines().any(|x|x==field){return Err("P13 calibration mismatch".into())}}
 let bytes=fs::read(dir.join("model.bin")).map_err(|e|e.to_string())?;
 let p=P13::from_model_bytes(&bytes)?;if p.model_bytes()?!=bytes{return Err("P13 roundtrip mismatch".into())}Ok(p)
}
pub fn supports(root:&Path,ensemble:&Path,id:&str,year:&str,rows:&[Issued],p:&P13)->Result<Vec<([[f64;N];H],Vector)>,String>{
 let prefix=format!("c024-assessment-{year}-42-{id}");
 let tm=read(&root.join(format!("{prefix}-TM-B/output/predictions.csv")))?;
 let reference=read(&ensemble.join(format!("{prefix}-P13/output/predictions.csv")))?;
 if tm.len()!=rows.len()*H||reference.len()!=tm.len(){return Err("assessment support cohort mismatch".into())}
 let mut out=Vec::with_capacity(rows.len());for(i,row)in rows.iter().enumerate(){let support=p.support(&row.members)?;
 let mut shift=[0.;H];for h in 0..H{let k=i*H+h;for r in [&tm[k],&reference[k]]{if r.origin!=row.origin||r.lead!=h+1||r.target.to_bits()!=row.target[h].to_bits(){return Err("assessment support alignment".into())}}
 if P13::median(&support[h]).to_bits()!=reference[k].prediction.to_bits(){return Err("P13 median parity failure".into())}
 let sum=row.members.iter().map(|v|v[h]).sum::<f64>();shift[h]=(sum+tm[k].prediction)/5.-sum/4.;
 }out.push((support,shift));}Ok(out)
}
