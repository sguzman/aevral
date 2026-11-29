// Extract original model-level code at CI time, without changing frozen Rust source.
#[path="../src/adam.rs"] mod adam;
#[path="../src/dense.rs"] mod dense;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/structured.rs"] mod structured;
#[path="../src/features/tournament/neural/strategy/objectives.rs"] mod objectives;
use adam::Adam;use dense::Dense;use structured::Structured;use objectives::Objective;
use std::time::Instant;
const D:usize=80;const Y:usize=24;const GUARD:f64=1400.;
struct OriginInput{origin:i64,x:[f64;D],recent:[f64;Y]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/order.rs"));
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/strategy.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let rows:Vec<_>=(0..8).map(|i|TrainingRow{input:OriginInput{origin:i*1440,x:std::array::from_fn(|j|(((j+i as usize)%17)as f64-8.)/32.),recent:std::array::from_fn(|j|10.+j as f64/8.+i as f64/4.)},normalized_target:std::array::from_fn(|j|(j as f64-12.)/32.+i as f64/16.)}).collect();
 let refs:Vec<_>=rows.iter().collect();let r=&rows[0].input;
 for label in ["joint-mlp64","daily-residual-mlp64","difference-mlp64","mae-mlp64","huber-mlp64","pinball-median","lead-early","lead-late","bound-clamp","bound-penalty","trajectory-slope","trajectory-curvature","joint-nhits64","daily-residual-nhits64","difference-nhits64","mae-nhits64","huber-nhits64","multitask-mean","multitask-mean-change","pinball-multi","perlead-h8","perlead-h16","dirrec-h8","dirrec-h16","recursive-h16","recursive-h32","correction-affine","correction-h16"]{
  let mut m=Forecast::new(label,42,10.,5.).unwrap();
  row(&format!("{label}-config"),&[m.parameters() as f64,m.updates() as f64]);
  row(&format!("{label}-initial"),&m.predict(r).unwrap());row(&format!("{label}-raw"),&m.raw_predict(r).unwrap());row(&format!("{label}-crossings"),&[m.crossings(r).unwrap() as f64]);
  let clips=train(&mut m,&refs,2,42,Instant::now(),None).unwrap();row(&format!("{label}-clips"),&[clips as f64]);
  row(&format!("{label}-trained"),&m.predict(r).unwrap());row(&format!("{label}-trained-raw"),&m.raw_predict(r).unwrap());row(&format!("{label}-trained-crossings"),&[m.crossings(r).unwrap() as f64]);
 }
}
