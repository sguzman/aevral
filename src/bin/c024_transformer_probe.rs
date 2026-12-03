//! Synthetic architecture timing, no historical fits.
use aevral::{adam::Adam,c024_tokens::Recipe,c024_transformer_model::Network};
use std::time::Instant;
fn main()->Result<(),String>{
 println!("recipe,parameters,steps,seconds,projected_seconds_2x,model_bytes,status");
 for r in [Recipe::ItA,Recipe::ItB,Recipe::PtB,Recipe::PtC]{
  let mut m=Network::new(r,42);let mut opt=Adam::new(m.parameters(),0.001);
  let x:Vec<Vec<f64>>=(0..128).map(|i|(0..r.track().width()).map(|j|((i*17+j*13)%97)as f64/48.-1.).collect()).collect();
  let y:Vec<[f64;24]>=(0..128).map(|i|std::array::from_fn(|j|((i+j)%31)as f64/15.-1.)).collect();
  let start=Instant::now();
  for i in 0..128{m.step(&x[i],&y[i],&mut opt)?;}
  let s=start.elapsed().as_secs_f64();let projected=s*8192.*12./128.*2.;
  let bytes=m.save()?;let z=Network::load(&bytes,r)?;
  if m.forward(&x[0])?!=z.forward(&x[0])?{return Err("reload mismatch".into())}
  println!("{r:?},{},128,{s:.9},{projected:.3},{},{}",m.parameters(),bytes.len(),if projected<=1800.{"feasible"}else{"over-budget"});
 }Ok(())
}
