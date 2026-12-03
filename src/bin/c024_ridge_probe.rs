//! Full-size synthetic ridge feasibility, no historical fits.
use aevral::{c024_features::Track,c024_model::{Input,TrainRow,TargetScale,ModelAdapter},c024_ridge::Ridge};
use std::time::{Duration,Instant};
fn main()->Result<(),String>{
 println!("track,rows,width,parameters,seconds,projected_seconds_2x,model_bytes,status");
 for track in [Track::A,Track::B,Track::C]{
 let rows:Vec<_>=(0..8192).map(|i|TrainRow{input:Input{origin:i*60,values:(0..track.width()).map(|j|((i as usize*17+j*13)%97)as f64/48.-1.).collect()},target:std::array::from_fn(|j|((i as usize+j)%31)as f64/15.-1.)}).collect();
 let cutoff=9000*60;let scale=TargetScale::new(15.,5.)?;
 let start=Instant::now();let m=Ridge::fit(track,cutoff,scale,&rows,Duration::from_secs(900))?;let seconds=start.elapsed().as_secs_f64();
 let b=m.save()?;let z=Ridge::load(&b,track,cutoff,scale)?;
 let x=Input{origin:cutoff-60,values:rows[0].input.values.clone()};
 if m.predict(&x)?.point!=z.predict(&x)?.point{return Err("reload mismatch".into())}
 println!("{track:?},8192,{},{},{seconds:.9},{:.3},{},{}",track.width(),m.parameters(),2.*seconds,b.len(),if seconds<=900.{"feasible"}else{"over-budget"});
 }
 Ok(())
}
