//! Independent paired P06 scorer; reads immutable predictions only.
use aevral::c024_score::{read,paired};
use std::{fs::File,io::BufReader,path::Path};
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=2{return Err("usage: c024_transfer_audit extracted-root".into())}
 let root=Path::new(&a[1]);
 println!("year,recipe,station,group,lead,n,local_mae,pooled_mae,local_rmse,pooled_rmse,local_bias,pooled_bias,mae_ratio");
 for year in ["2024","2025"]{for recipe in ["MC-C","PT-C","dense-C"]{for id in ["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL","NZAA","WSSS"]{
 let held=["NZAA","WSSS"].contains(&id);
 let group=if held{"held-out"}else{"core"};
 let pool=root.join(format!("c024-p06-{year}-pooled-{recipe}/output/{id}-predictions.csv"));
 let local=if held{root.join(format!("c024-p06-{year}-{id}-{recipe}/output/{id}-predictions.csv"))}else{root.join(format!("local-{id}-{year}-{recipe}/predictions.csv"))};
 let load=|p:&Path|read(BufReader::new(File::open(p).map_err(|e|format!("{}: {e}",p.display()))?));
 let l=load(&local)?;let p=load(&pool)?;
 let (lm,pm)=paired(&l,&p)?;
 for h in 0..25{let(l,p)=(lm[h],pm[h]);if l.mae()<=0.{return Err("zero local MAE".into())}println!("{year},{recipe},{id},{group},{h},{},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12}",l.n,l.mae(),p.mae(),l.rmse(),p.rmse(),l.bias(),p.bias(),p.mae()/l.mae());}
 }}}
 Ok(())
}
