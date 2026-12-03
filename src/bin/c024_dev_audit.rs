//! Independent prediction alignment and scoring for the locked first batch.
use aevral::c024_score::{self,Row};
use std::{fs::File,io::BufReader,path::Path};
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn main()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();if args.len()!=2{return Err("usage: c024_dev_audit extracted-root".into())}
 let root=Path::new(&args[1]);
 println!("station,model,lead,n,mae,rmse,bias,relative_mae_persistence");
 for (station,n) in [("KSEA",7730),("KORD",8177)]{
  let base=read(&root.join(format!("c024-dev-{station}-persistence/output/predictions.csv")))?;
  if base.len()!=n*24{return Err("unexpected cohort size".into())}
  for model in ["IT-A","IT-B","PT-B","PT-C","dense-A","dense-B","dense-C","ridge-A","ridge-B","ridge-C","incumbent","persistence","daily"]{
   let rows=read(&root.join(format!("c024-dev-{station}-{model}/output/predictions.csv")))?;
   let (m,b)=c024_score::paired(&rows,&base)?;
   for h in 0..25{println!("{station},{model},{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/b[h].mae());}
  }
 }Ok(())
}
