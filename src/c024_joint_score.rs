//! Independent empirical joint-path scores for C024 P08.
use crate::c024_joint::{Vector,H,N};
#[derive(Clone,Debug)]
pub struct Extreme{pub median:f64,pub abs_error:f64,pub crps:f64,pub brier:[f64;3],pub events:[usize;3],pub coverage:[usize;2],pub width:[f64;2],pub lower_miss:[usize;2],pub upper_miss:[usize;2]}
pub fn thresholds(mut values:Vec<f64>)->Result<[f64;3],String>{
 if values.is_empty()||values.iter().any(|x|!x.is_finite()){return Err("invalid threshold library".into())}
 values.sort_by(f64::total_cmp);let n=values.len();
 Ok([1,5,9].map(|q|values[(q*n).div_ceil(10)-1]))
}
pub fn extreme(mut p:[f64;N],y:f64,t:[f64;3])->Result<Extreme,String>{
 if !y.is_finite()||p.iter().chain(t.iter()).any(|v|!v.is_finite())||t.windows(2).any(|w|w[0]>w[1]){return Err("invalid extreme input".into())}
 p.sort_by(f64::total_cmp);
 let n=N as f64;
 let abs=p.iter().map(|v|(v-y).abs()).sum::<f64>()/n;
 let pair=p.iter().enumerate().map(|(i,v)|(2.*i as f64-n+1.)*v).sum::<f64>()/(n*n);
 let events=t.map(|v|usize::from(y>v));
 let brier=std::array::from_fn(|i|{let prob=p.iter().filter(|&&v|v>t[i]).count()as f64/n;(prob-events[i]as f64).powi(2)});
 let low=[9,4];let high=low.map(|i|N-1-i);
 let lower_miss=low.map(|i|usize::from(y<p[i]));let upper_miss=high.map(|i|usize::from(y>p[i]));
 Ok(Extreme{median:p[49],abs_error:(p[49]-y).abs(),crps:abs-pair,brier,events,coverage:std::array::from_fn(|i|1-lower_miss[i]-upper_miss[i]),width:std::array::from_fn(|i|p[high[i]]-p[low[i]]),lower_miss,upper_miss})
}
pub fn extrema(p:&[Vector;N],y:&Vector,lo:[f64;3],hi:[f64;3])->Result<(Extreme,Extreme),String>{
 if p.iter().flatten().chain(y.iter()).any(|x|!x.is_finite()){return Err("nonfinite trajectory".into())}
 let min=|v:&Vector|v.iter().copied().fold(f64::INFINITY,f64::min);
 let max=|v:&Vector|v.iter().copied().fold(f64::NEG_INFINITY,f64::max);
 Ok((extreme(p.map(|v|min(&v)),min(y),lo)?,extreme(p.map(|v|max(&v)),max(y),hi)?))
}
fn norm(a:&Vector,b:&Vector)->f64{a.iter().zip(b).map(|(x,y)|(x-y).powi(2)).sum::<f64>().sqrt()}
pub fn pair_term(p:&[Vector;N])->f64{
 let mut sum=0.;for i in 0..N{for j in 0..i{sum+=norm(&p[i],&p[j]);}}sum/(N*N)as f64
}
pub fn energy(p:&[Vector;N],y:&Vector,pair:f64)->Result<f64,String>{
 let v=p.iter().map(|x|norm(x,y)).sum::<f64>()/N as f64-pair;
 if !v.is_finite()||!pair.is_finite()||pair<0.{return Err("invalid energy score".into())}Ok(v)
}
pub fn variogram(p:&[Vector;N],y:&Vector)->Result<f64,String>{
 let mut sum=0.;for i in 0..H{for j in 0..i{let obs=(y[i]-y[j]).abs().sqrt();let pred=p.iter().map(|v|(v[i]-v[j]).abs().sqrt()).sum::<f64>()/N as f64;sum+=(obs-pred).powi(2);}}
 let v=sum/276.;if !v.is_finite(){return Err("invalid variogram".into())}Ok(v)
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn constant(){let p=[[2.;H];N];let y=[3.;H];let(a,b)=extrema(&p,&y,[1.,2.,3.],[1.,2.,3.]).unwrap();for x in [a,b]{assert_eq!(x.crps,1.);assert_eq!(x.abs_error,1.);assert_eq!(x.brier,[0.,1.,0.]);assert_eq!(x.coverage,[0,0]);assert_eq!(x.upper_miss,[1,1]);}assert!((energy(&p,&y,pair_term(&p)).unwrap()-24f64.sqrt()).abs()<1e-12);assert_eq!(variogram(&p,&y).unwrap(),0.);}
 #[test]fn crps_direct(){let p=std::array::from_fn(|i|i as f64/4.);let y=7.3;let s=extreme(p,y,[0.,7.,30.]).unwrap();let a=p.iter().map(|x|(x-y).abs()).sum::<f64>()/N as f64;let mut b=0.;for x in p{for z in p{b+=(x-z).abs();}}assert!((s.crps-(a-b/(2*N*N)as f64)).abs()<1e-12);}
 #[test]fn shifted_energy_pair(){let p=std::array::from_fn(|i|std::array::from_fn(|h|(i*h)as f64/16.));let q=p.map(|v|std::array::from_fn(|h|v[h]+h as f64/8.));assert_eq!(pair_term(&p),pair_term(&q));assert_eq!(thresholds((1..=10).map(|i|i as f64).collect()).unwrap(),[1.,5.,9.]);}
}
