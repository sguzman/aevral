//! Locked-test baseline evaluation on the independently locked C021 cohort.
use aevral::{electricity::{Grid,Split,Climatology,Stats},weather};
use std::{fs::File,io::{BufReader,BufWriter,Write},path::Path};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a=std::env::args().collect::<Vec<_>>();assert_eq!(a.len(),5,"grid.csv origins.csv output-directory finalists-lock");
 if std::fs::read_to_string(&a[4])?!="L02\nL01\nT03\n"{return Err("invalid finalist lock".into())}
 if Path::new(&a[3]).join("test-predictions.csv").exists(){return Err("refusing to overwrite locked test predictions".into())}
 let grid=Grid::read(BufReader::new(File::open(&a[1])?))?;
 let origins=grid.verify_origins(BufReader::new(File::open(&a[2])?))?;
 let mut counts=[0;3];for &(_,s)in &origins{counts[match s{Split::Train=>0,Split::Validation=>1,Split::Test=>2}]+=1;}
 assert_eq!(counts,[50794,17497,17280]);
 println!("cohort-parity,{},{},{}",counts[0],counts[1],counts[2]);
 let c=Climatology::fit(&grid,weather::minute("2024-01-01 00:00")?);
 let out=Path::new(&a[3]);std::fs::create_dir_all(out)?;
 let mut pred=BufWriter::new(File::create(out.join("test-predictions.csv"))?);
 writeln!(pred,"origin_minute,lead,target_mw,persistence_mw,daily_mw,weekly_mw,climatology_mw,operator_mw")?;
 let mut scores=[[Stats::default();25];4];let mut common=[[Stats::default();25];5];let mut peak=[Stats::default();4];
 let mut peak_operator=[Stats::default();5];let mut matched_origins=0;
 for (i,s) in origins{if s!=Split::Test{continue}
  let t=grid.start+i as i64*60;let y=grid.target(i);let p=[ [grid.history(i)[167];24],grid.daily(i),grid.weekly(i),c.predict(t)];let op=grid.operator(i);
  let actual_peak=y.iter().copied().fold(f64::NEG_INFINITY,f64::max);
  let complete=op.iter().all(Option::is_some);if complete{matched_origins+=1;}
  for j in 0..24{
   let h=j+1;let actual=y[j];let v=op[j];
   writeln!(pred,"{t},{h},{actual},{},{},{},{},{}",p[0][j],p[1][j],p[2][j],p[3][j],v.map(|x|x.to_string()).unwrap_or_default())?;
   for k in 0..4{scores[k][0].add(actual,p[k][j]);scores[k][h].add(actual,p[k][j]);if let Some(_) = v{common[k][0].add(actual,p[k][j]);common[k][h].add(actual,p[k][j]);}}
   if let Some(v)=v{common[4][0].add(actual,v);common[4][h].add(actual,v);}
  }
  for k in 0..4{let v=p[k].iter().copied().fold(f64::NEG_INFINITY,f64::max);peak[k].add(actual_peak,v);if complete{peak_operator[k].add(actual_peak,v);}}
  if complete{peak_operator[4].add(actual_peak,op.iter().flatten().copied().fold(f64::NEG_INFINITY,f64::max));}
 }
 pred.flush()?;
 let mut m=BufWriter::new(File::create(out.join("test-metrics.csv"))?);
 writeln!(m,"cohort,model,lead,n,mae_mw,rmse_mw,wape_pct,bias_mw")?;
 let names=["persistence","daily","weekly","climatology","operator"];
 for (cohort,all) in [("all",scores.as_slice()),("operator-matched",common.as_slice())]{
  for(k,series)in all.iter().enumerate(){for(h,s)in series.iter().enumerate(){if s.n==0{continue}let v=s.metrics();let line=format!("{cohort},{},{h},{},{:.9},{:.9},{:.9},{:.9}",names[k],s.n,v[0],v[1],v[2],v[3]);writeln!(m,"{line}")?;if h==0{println!("{line}");}}}
 }
 let mut p=BufWriter::new(File::create(out.join("test-peak.csv"))?);
 writeln!(p,"cohort,model,origins,mae_mw,rmse_mw,wape_pct,bias_mw")?;
 for(cohort,all)in [("all",peak.as_slice()),("operator-complete-origin",peak_operator.as_slice())]{for(k,s)in all.iter().enumerate(){if s.n==0{continue}let v=s.metrics();writeln!(p,"{cohort},{},{},{:.9},{:.9},{:.9},{:.9}",names[k],s.n,v[0],v[1],v[2],v[3])?;}}
 println!("operator-complete-origins,{matched_origins}");
 Ok(())
}
