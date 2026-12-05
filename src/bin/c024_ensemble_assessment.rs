//! Frozen P07 inference only. Inputs must be independently verified seed42 artifacts.
use aevral::{c024_score::{self,Row},c024_stack_infer,features::tournament::{Fold,p13::P13},weather};
use std::{fs::{self,File},io::{BufReader,BufWriter,Write},path::Path};
#[allow(dead_code)]
#[path="../../campaigns/014-probabilistic/core.rs"]
mod probability;
const SITES:[&str;8]=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"];
const MEMBERS:[&str;10]=["incumbent","E08-L","E08-R","E08-M","MC-C","PT-C","MB-C","SD-C","MM-C","TM-B"];
const STACKS:[&str;4]=["stack-global","stack-lead","stack-spread-season","stack-city-shrinkage"];
fn season(t:i64)->Result<usize,String>{let s=weather::format_minute(t)?;match s.get(5..7).ok_or("date")?{"12"|"01"|"02"=>Ok(0),"03"|"04"|"05"=>Ok(1),"06"|"07"|"08"=>Ok(2),"09"|"10"|"11"=>Ok(3),_=>Err("month".into())}}
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn run(root:&Path,cal:&Path,year:&str,id:&str,out:&Path)->Result<(),String>{
 let site=SITES.iter().position(|s|*s==id).ok_or("unknown site")?;
 if !["2025","2026"].contains(&year){return Err("invalid year".into())}
 let fold=Fold::retrospective(year)?;let yr=year.parse::<i64>().map_err(|_|"year")?;
 let all=MEMBERS.iter().map(|m|read(&root.join(format!("c024-assessment-{year}-42-{id}-{m}/output/predictions.csv")))).collect::<Result<Vec<_>,_>>()?;
 for a in &all[1..]{c024_score::paired(&all[0],a)?;}
 let io=|e:std::io::Error|e.to_string();
 let pdir=cal.join(format!("p13-{year}/{id}/output"));
 let meta=fs::read_to_string(pdir.join("metadata.txt")).map_err(io)?;
 for field in [format!("station={id}"),format!("assessment_year={year}"),format!("cutoff={}",fold.start)]{if !meta.lines().any(|x|x==field){return Err("P13 calibration mismatch".into())}}
 let bytes=fs::read(pdir.join("model.bin")).map_err(io)?;let p13=P13::from_model_bytes(&bytes)?;if p13.model_bytes()?!=bytes{return Err("P13 reload mismatch".into())}
 let mut stacks=Vec::new();
 for name in STACKS{let dir=cal.join(format!("stack-{year}/{name}/output"));let meta=fs::read_to_string(dir.join("metadata.txt")).map_err(io)?;
 for field in [format!("recipe={name}"),format!("assessment_year={year}"),format!("cutoff={}",fold.start)]{if !meta.lines().any(|x|x==field){return Err("stack calibration mismatch".into())}}
 stacks.push(c024_stack_infer::reload(&fs::read(dir.join("model.bin")).map_err(io)?,yr,name)?);}
 let mut names=vec!["E08".to_string(),"P13".to_string()];names.extend(MEMBERS[4..].iter().map(|m|format!("E08-plus-{m}")));names.extend(STACKS.map(str::to_string));
 fs::create_dir_all(out).map_err(io)?;
 let mut writers=Vec::new();for name in &names{let d=out.join(format!("c024-assessment-{year}-42-{id}-{name}/output"));fs::create_dir_all(&d).map_err(io)?;let mut w=BufWriter::new(File::create(d.join("predictions.csv")).map_err(io)?);writeln!(w,"origin,lead,target_c,prediction_c").map_err(io)?;writers.push(w);}
 let mut prob:[probability::Metrics;25]=std::array::from_fn(|_|probability::Metrics::default());
 for k in (0..all[0].len()).step_by(24){
  let origin=all[0][k].origin;if origin<fold.start-60||origin+1440>=fold.end{return Err("assessment origin outside fold".into())}
  let members=std::array::from_fn(|j|std::array::from_fn(|h|all[j][k+h].prediction));
  let support=p13.support(&members)?;
  for h in 0..24{let r=&all[0][k+h];let p:[f64;10]=std::array::from_fn(|j|all[j][k+h].prediction);let sum=p[..4].iter().sum::<f64>();let issued=probability::distribution(&support[h],r.target);prob[0].add(r.target,&issued);prob[h+1].add(r.target,&issued);
   let mut values=vec![sum/4.,issued.median];values.extend(p[4..].iter().map(|v|(sum+v)/5.));
   let spread=p[..4].iter().copied().fold(f64::NEG_INFINITY,f64::max)-p[..4].iter().copied().fold(f64::INFINITY,f64::min);
   for (j,(threshold,w))in stacks.iter().enumerate(){values.push(c024_stack_infer::infer(STACKS[j],*threshold,w,&p,h+1,season(origin+60*(h+1)as i64)?,spread,site)?);}
   for(w,v)in writers.iter_mut().zip(values){if !v.is_finite(){return Err("nonfinite ensemble".into())}writeln!(w,"{origin},{},{},{}",h+1,r.target,v).map_err(io)?;}
  }
 }
 for w in &mut writers{w.flush().map_err(io)?;}
 let mut w=File::create(out.join(format!("{id}-P13-probability.csv"))).map_err(io)?;
 write!(w,"station,year,lead,n,crps").map_err(io)?;for q in probability::QUANTILES{write!(w,",pinball_{q}").map_err(io)?;}for c in probability::LEVELS{write!(w,",coverage_{c},width_{c},interval_score_{c}").map_err(io)?;}writeln!(w).map_err(io)?;
 for(h,m)in prob.iter().enumerate(){let n=m.n as f64;if m.n==0||m.distribution_n!=m.n{return Err("incomplete probability score".into())}write!(w,"{id},{year},{h},{},{:.12}",m.n,m.crps/n).map_err(io)?;for v in m.pinball{write!(w,",{:.12}",v/n).map_err(io)?;}for j in 0..4{write!(w,",{:.12},{:.12},{:.12}",m.coverage[j]/n,m.width[j]/n,m.interval_score[j]/n).map_err(io)?;}writeln!(w).map_err(io)?;}
 Ok(())
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();if a.len()!=6{return Err("usage: c024_ensemble_assessment extracted-root calibration-root year station output-root".into())}run(Path::new(&a[1]),Path::new(&a[2]),&a[3],&a[4],Path::new(&a[5]))}
