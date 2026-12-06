use aevral::{c024_model::{CORE_SITES,Input,TrainRow,TargetScale,FitConfig,ModelAdapter,DenseControl},c024_features::Track,c024_moderntcn::{ModernTcnAdapter,Recipe as Mc},c024_transformer_model::TransformerAdapter,c024_tokens::Recipe as Pt};
use std::time::{Instant,Duration};
fn main()->Result<(),String>{
 let cutoff=600000;let scale=TargetScale::new(15.,5.)?;
 let rows:Vec<_>=(0..128).map(|i|TrainRow{input:Input{origin:60*(i%16) as i64,values:(0..Track::C.width()).map(|j|((i*17+j*13)%97)as f64/48.-1.).collect()},target:std::array::from_fn(|j|((i+j)%31)as f64/15.-1.)}).collect();
 let sites:Vec<_>=(0..128).map(|i|CORE_SITES[i/16]).collect();
 let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(120)};
 println!("recipe,parameters,train_seconds,eval_seconds,projected_fit_2x,projected_total_2x,bytes,status");
 for r in ["MC-C","PT-C","dense-C"]{
 let t=Instant::now();let m:Box<dyn ModelAdapter>=match r{"MC-C"=>Box::new(ModernTcnAdapter::fit_pooled(Mc::McC,cutoff,scale,&rows,cfg,&sites)?),"PT-C"=>Box::new(TransformerAdapter::fit_pooled(Pt::PtC,cutoff,scale,&rows,cfg,&sites)?),_=>Box::new(DenseControl::fit_pooled(Track::C,cutoff,scale,&rows,&sites,cfg)?)};
 let fit=t.elapsed().as_secs_f64();let bytes=m.save()?;let z:Box<dyn ModelAdapter>=match r{"MC-C"=>Box::new(ModernTcnAdapter::load(&bytes,Mc::McC,cutoff,scale)?),"PT-C"=>Box::new(TransformerAdapter::load(&bytes,Pt::PtC,cutoff,scale)?),_=>Box::new(DenseControl::load(&bytes,Track::C,cutoff,scale)?)};
 let t=Instant::now();for row in &rows{let x=Input{origin:cutoff,values:row.input.values.clone()};std::hint::black_box(z.predict(&x)?);}
 let eval=t.elapsed().as_secs_f64();let x=Input{origin:cutoff,values:rows[0].input.values.clone()};if z.save()?!=bytes||m.predict(&x)?.point!=z.predict(&x)?.point{return Err("reload mismatch".into())}
 let f=2.*fit*8192.*12./256.;let total=f+2.*eval*87610./128.;
 println!("{r},{},{fit:.9},{eval:.9},{f:.3},{total:.3},{},{}",m.parameters(),bytes.len(),if f<=1500.&&total<=1700.{"feasible"}else{"over-budget"});
 }
 Ok(())
}
