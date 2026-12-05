//! Paired assessment comparisons, fixed calendar blocks and equal-city aggregation.
use aevral::{c024_bootstrap as boot,c024_score as score,features::tournament::Fold};
use std::{path::Path,fs::File,io::BufReader};
fn load(root:&Path,year:&str,seed:&str,site:&str,model:&str)->Result<Vec<score::Row>,String>{
 let p=root.join(format!("c024-assessment-{year}-{seed}-{site}-{model}/output/predictions.csv"));
 score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))
}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=7{return Err("usage: c024_assessment_bootstrap extracted-root year seed candidate control site-list".into())}
 let root=Path::new(&a[1]);let(year,seed,candidate,control)=(&a[2],&a[3],&a[4],&a[5]);
 if !["2025","2026"].contains(&year.as_str())||!["42","123"].contains(&seed.as_str()){return Err("invalid year or seed".into())}
 let sites:Vec<_>=a[6].split(',').collect();
 let mut sorted=sites.clone();sorted.sort_unstable();sorted.dedup();
 if sorted.len()!=sites.len()||sites.iter().any(|s|!["KSEA","KORD","KLAX","KLGA","KMIA","KDEN","KPHX","PHNL"].contains(s)){return Err("invalid site set".into())}
 let fold=Fold::retrospective(year)?;
 let mut blocks:[Vec<Vec<boot::Block>>;3]=std::array::from_fn(|_|Vec::new());
 let(mut equal_candidate,mut equal_control,mut pooled_candidate,mut pooled_control,mut total_n)=(0.,0.,0.,0.,0usize);
 for site in &sites{
  let x=load(root,year,seed,site,candidate)?;let y=load(root,year,"42",site,control)?;
  let(m,b)=score::paired(&x,&y)?;
  equal_candidate+=m[0].mae();equal_control+=b[0].mae();pooled_candidate+=m[0].mae()*m[0].n as f64;pooled_control+=b[0].mae()*b[0].n as f64;total_n+=m[0].n;
  for(i,w)in boot::WIDTHS.into_iter().enumerate(){
   let mut v=vec![boot::Block::default();boot::block_count(fold.start,fold.end,w)?];
   for(r,t)in x.iter().zip(&y){let k=boot::block_index(r.origin,fold.start,fold.end,w)?;v[k].add(r.target,r.prediction,t.prediction)?;}
   blocks[i].push(v);
  }
 }
 println!("year,seed,candidate,control,sites,width,replicates,valid,ratio,lower,upper,equal_candidate_mae,equal_control_mae,pooled_candidate_mae,pooled_control_mae,n");
 for(i,w)in boot::WIDTHS.into_iter().enumerate(){
  let r=boot::paired(&blocks[i])?;let lower=r.lower.map(|v|format!("{v:.12}")).unwrap_or_default();let upper=r.upper.map(|v|format!("{v:.12}")).unwrap_or_default();
  println!("{year},{seed},{candidate},{control},{},{w},{},{},{:.12},{lower},{upper},{:.12},{:.12},{:.12},{:.12},{total_n}",sites.len(),boot::REPLICATES,r.valid,r.estimate,equal_candidate/sites.len() as f64,equal_control/sites.len() as f64,pooled_candidate/total_n as f64,pooled_control/total_n as f64);
 }
 Ok(())
}
