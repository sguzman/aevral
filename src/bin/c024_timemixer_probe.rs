//! Synthetic TimeMixer CPU timing; no historical training or assessment.
use aevral::{adam::Adam,c024_timemixer::{TimeMixer,Recipe}};
use std::time::Instant;
fn main()->Result<(),String>{
 println!("recipe,parameters,steps,seconds,projected_seconds_2x,model_bytes,status");
 for r in [Recipe::MmB,Recipe::MmC]{
  let mut m=TimeMixer::new(r,42);let mut opt=Adam::new(m.parameters(),0.001);
  let x:Vec<Vec<f64>>=(0..128).map(|i|(0..r.track().width()).map(|j|((i*17+j*13)%97)as f64/48.-1.).collect()).collect();
  let y:Vec<[f64;24]>=(0..128).map(|i|std::array::from_fn(|j|((i+j)%31)as f64/15.-1.)).collect();
  let now=Instant::now();
  for i in 0..128{m.step(&x[i],&y[i],&mut opt)?;}
  let s=now.elapsed().as_secs_f64();let projected=s*8192.*12./128.*2.;
  let bytes=m.save()?;let z=TimeMixer::load(&bytes,r)?;
  if m.forward(&x[0])?!=z.forward(&x[0])?||bytes!=z.save()?{return Err("reload mismatch".into())}
  println!("{r:?},{},128,{s:.9},{projected:.3},{},{}",m.parameters(),bytes.len(),if projected<=1800.{"feasible"}else{"over-budget"});
 }Ok(())
}
