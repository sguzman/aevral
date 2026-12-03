//! Synthetic CPU timing only, no historical data or campaign fits.
use aevral::{c024_features::Track,c024_model::{DenseControl,FitConfig,Input,ModelAdapter,TargetScale,TrainRow}};
use std::time::{Duration,Instant};
fn main()->Result<(),String>{
 println!("track,width,parameters,rows,epochs,seconds,projected_seconds_2x,model_bytes,status");
 for track in [Track::A,Track::B,Track::C]{
  let rows:Vec<_>=(0..256).map(|i|TrainRow{input:Input{origin:i*60,values:(0..track.width()).map(|j|((i as usize*17+j*13)%97)as f64/48.-1.).collect()},target:std::array::from_fn(|j|((i as usize+j)%31)as f64/15.-1.)}).collect();
  let scale=TargetScale::new(15.,5.)?;let cutoff=1000*60;
  let now=Instant::now();
  let m=DenseControl::fit(track,cutoff,scale,&rows,FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(120)})?;
  let seconds=now.elapsed().as_secs_f64();let projected=seconds*8192./256.*12./2.*2.;
  let bytes=m.save()?;let restored=DenseControl::load(&bytes,track,cutoff,scale)?;
  let x=Input{origin:cutoff-60,values:rows[0].input.values.clone()};
  if m.predict(&x)?.point!=restored.predict(&x)?.point{return Err("reload mismatch".into())}
  println!("{track:?},{},{},256,2,{seconds:.9},{projected:.3},{},{}",track.width(),m.parameters(),bytes.len(),if projected<=1800.{"feasible"}else{"over-budget"});
 }Ok(())
}
