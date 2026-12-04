//! Independent P03 OOF artifact scoring against frozen origin lists and persistence.
use aevral::c024_score::{self,Row};
use std::{fs::{self,File},io::BufReader,path::Path};
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=5{return Err("usage: c024_oof_audit extracted-root station year frozen-log".into())}
 let root=Path::new(&a[1]);let station=&a[2];let year=&a[3];
 let frozen=fs::read_to_string(&a[4]).map_err(|e|e.to_string())?;
 let origins=frozen.lines().filter_map(|l|l.strip_prefix(&format!("eval_origin,{station},"))).map(|v|v.parse::<i64>().map_err(|_|"invalid frozen origin")).collect::<Result<Vec<_>,_>>()?;
 let base=read(&root.join(format!("c024-oof-{year}-{station}-persistence/output/predictions.csv")))?;
 if base.len()!=origins.len()*24||base.chunks_exact(24).map(|r|r[0].origin).ne(origins.iter().copied()){return Err("frozen evaluation origin mismatch".into())}
 let matrix=include_str!("../../campaigns/024-multicity-exotics/P03-matrix.csv");
 println!("station,year,model,lead,n,mae,rmse,bias,relative_mae_persistence");
 for l in matrix.lines().skip(1){let p:Vec<_>=l.split(',').collect();if p[0]!=station||p[1]!=year||p[2]!="42"||p[5]=="budget-blocked"{continue}
  let model=p[3];let dir=root.join(format!("c024-oof-{year}-{station}-{model}/output"));
  let rows=read(&dir.join("predictions.csv"))?;
  let (m,b)=c024_score::paired(&rows,&base)?;
  let meta=fs::read_to_string(dir.join("metadata.txt")).map_err(|e|e.to_string())?;
  for field in [format!("station={station}"),format!("model={model}"),format!("seed=42"),format!("full_train={}",p[6]),format!("eval={}",p[7])]{if !meta.lines().any(|x|x==field){return Err(format!("metadata mismatch {model}: {field}"))}}
  // Historical P02 artifacts predate explicit fit-origin exports. Their immutable
  // protocol and selected-origin fingerprints are checked by the reuse workflow.
  if p[5]=="reuse"{
   for h in 0..25{println!("{station},{year},{model},{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/b[h].mae());}
   continue
  }
  let fit=fs::read_to_string(dir.join("fit-origins.txt")).map_err(|e|e.to_string())?;
  let fit=fit.lines().map(|v|v.parse::<i64>().map_err(|_|"invalid fit origin")).collect::<Result<Vec<_>,_>>()?;
  let cutoff=meta.lines().find_map(|l|l.strip_prefix("cutoff=")).ok_or("missing cutoff")?.parse::<i64>().map_err(|_|"invalid cutoff")?;
  let n=if model=="incumbent"{p[6].parse::<usize>().map_err(|_|"train count")?}else if model.starts_with("E08-"){32768}else if p[4]=="no-fit"{0}else{8192};
  if fit.len()!=n||fit.windows(2).any(|w|w[0]>=w[1])||fit.iter().any(|o|*o<0||o%60!=0||o.checked_add(1440).is_none_or(|end|end>=cutoff)){return Err(format!("invalid fit cohort {model}"))}
  if n==8192{let expected=frozen.lines().filter_map(|l|l.strip_prefix(&format!("selected,{station},"))).map(|v|v.parse::<i64>().map_err(|_|"invalid selected origin")).collect::<Result<Vec<_>,_>>()?;if fit!=expected{return Err("selected origins mismatch".into())}}
  for h in 0..25{println!("{station},{year},{model},{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/b[h].mae());}
 }Ok(())
}
