//! P08 bounded trajectory execution and synthetic CPU qualification.
use aevral::{c024_joint as j,c024_joint_score as s};
use std::time::Instant;
fn evaluate(p:&[j::Vector;j::N],q:&[j::Vector;j::N],y:&j::Vector,lo:[f64;3],hi:[f64;3])->Result<[[f64;32];2],String>{
 let pair=jpair(p);let mut out=[[0.;32];2];
 for (i,paths) in [p,q].into_iter().enumerate(){
 let (a,b)=s::extrema(paths,y,lo,hi)?;
 let mut v=Vec::new();
 for x in [a,b]{v.extend([x.abs_error,x.crps]);v.extend(x.brier);v.extend(x.events.map(|z|z as f64));v.extend(x.coverage.map(|z|z as f64));v.extend(x.width);v.extend(x.lower_miss.map(|z|z as f64));v.extend(x.upper_miss.map(|z|z as f64));}
 // 16 metrics per extreme plus two joint metrics are stored separately below.
 out[i].copy_from_slice(&v);
 std::hint::black_box(s::energy(paths,y,if i==0{pair}else{jpair(paths)})?);
 std::hint::black_box(s::variogram(paths,y)?);
 }Ok(out)
}
fn jpair(p:&[j::Vector;j::N])->f64{s::pair_term(p)}
fn probe()->Result<(),String>{
 let n=26000;let count=16;let origins:Vec<_>=(0..n).map(|i|i as i64*60).collect();
 let raw:Vec<j::AnalogFeatures>= (0..n).map(|i|std::array::from_fn(|h|((i*7919+h*104729)%10007)as f64/1000.)).collect();
 let residuals:Vec<j::Vector>=(0..n).map(|i|std::array::from_fn(|h|((i*23+h*71)%211)as f64/20.)).collect();
 let lib=j::AnalogLibrary::new(origins,raw.clone(),residuals.clone(),n as i64*60+1441)?;
 let (_,l)=j::gaussian_fit(&residuals)?;
 let support=std::array::from_fn(|h|std::array::from_fn(|i|h as f64/4.+i as f64/30.));
 let shifted=std::array::from_fn(|h|support[h].map(|x|x+0.1*(h as f64).sin()));
 let y=[5.;j::H];let mut guard=0.;
 println!("method,origins,seconds,projected_2x_8761_seconds");
 for method in 0..4{let start=Instant::now();for k in 0..count{let mut rng=j::Rng(j::seed(0,2025,k*60,method+1,0));
 let ranks=match method{0=>j::independent(0,2025,k*60),1=>j::historical(&residuals,&mut rng)?,2=>j::gaussian(&l,&mut rng)?,_=>lib.ranks(&raw[k as usize*137])?};
 let p=j::paths(&support,&ranks)?;let q=j::paths(&shifted,&ranks)?;
 let a=evaluate(&p,&q,&y,[0.,5.,10.],[0.,5.,10.])?;guard+=a[0][0]+a[1][0];
 }let sec=start.elapsed().as_secs_f64();println!("{method},{count},{sec},{}",sec/count as f64*8761.*2.);}
 std::hint::black_box(guard);Ok(())
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();match a.get(1).map(String::as_str){Some("probe") if a.len()==2=>probe(),_=>Err("usage: c024_joint_run probe".into())}}
