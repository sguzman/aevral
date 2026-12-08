//! Synthetic CPU preflight; no historical labels, no scientific fits.
use aevral::{adam::Adam,c025_encoder::{Encoder,Kind}};
use std::time::Instant;
fn main(){
 let n=4096usize;
 let rows:Vec<_>=(0..64).map(|k|{
  let b:Vec<f64>=(0..122).map(|i|((i+3*k) as f64*0.13).sin()).collect();
  let t:Vec<f64>=(0..600).map(|i|((i+7*k) as f64*0.17).cos()).collect();
  let y:[f64;24]=std::array::from_fn(|j|((j+k) as f64*0.11).sin());(b,t,y)
 }).collect();
 println!("kind,parameters,synthetic_updates,seconds,projected_12_epochs_seconds,conservative_2x_seconds");
 for (name,kind) in [("flat",Kind::Flat),("spatial",Kind::Spatial),("temporal",Kind::Temporal)]{
  let mut model=Encoder::new(kind,42);let mut opt=Adam::new(model.parameters(),0.001);
  for (b,t,y) in &rows{model.step(b,t,y,&mut opt).unwrap();}
  let start=Instant::now();
  for i in 0..n{let(b,t,y)=&rows[i%rows.len()];model.step(b,t,y,&mut opt).unwrap();}
  let s=start.elapsed().as_secs_f64();let projection=s/n as f64*24496.*12.;
  let bytes=model.to_bytes().unwrap();let restored=Encoder::from_bytes(&bytes,kind).unwrap();
  assert_eq!(model.predict(&rows[0].0,&rows[0].1),restored.predict(&rows[0].0,&rows[0].1));
  println!("{name},{},{n},{s:.6},{projection:.3},{:.3}",model.parameters(),projection*2.);
  assert!(projection.is_finite()&&projection*2.<1500.,"CPU preflight exceeds conservative training limit");
 }
}
