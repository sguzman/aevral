#[path="../src/adam.rs"] mod adam;
#[path="../src/dense.rs"] mod dense;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/structured.rs"] mod structured;
use adam::Adam;use dense::Dense;use structured::Structured;use std::time::Instant;
const D:usize=80;const Y:usize=24;const GUARD:f64=1400.;
struct OriginInput{origin:i64,x:[f64;D]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/order.rs"));
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/candidate.rs"));
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/split.rs"));
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/optimization.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let rows:Vec<_>=(0..35).map(|i|TrainingRow{input:OriginInput{origin:i*1440,x:std::array::from_fn(|j|(((j+i as usize)%17)as f64-8.)/32.)},normalized_target:std::array::from_fn(|j|(j as f64-12.)/32.+(i%7) as f64/16.)}).collect();
 let refs:Vec<_>=rows.iter().collect();
 for c in candidates().unwrap().into_iter().filter(|c|c.stochastic){
  let cfg=config(c).unwrap();let id=c.id;
  row(&format!("{id}-config"),&[cfg.epochs as f64,cfg.batch as f64,cfg.lr,cfg.decay, cfg.rate(0),cfg.rate(cfg.epochs-1)]);
  for probe in [true,false]{
   let name=format!("{id}-{}",if probe{"probe"}else{"full"});
   let (m,a)=train(c,&refs,42,Instant::now(),probe,None).unwrap();
   row(&format!("{name}-accounting"),&[a.epochs as f64,a.selected_epoch as f64,a.updates as f64,a.examples as f64,a.clips as f64,a.fit as f64,a.val as f64,a.purged as f64]);
   row(&format!("{name}-predict"),&m.predict(input(c.family,&rows[0].input)).unwrap());
  }
 }
}
