//! C025 matched model primitives; normalized targets; no assessment access.
use crate::{dense::Dense,adam::Adam};
use std::time::Instant;
pub struct Row{pub x:Vec<f64>,pub y:[f64;24]}
pub fn ridge(rows:&[Row],d:usize,deadline:Instant)->Result<Vec<f64>,String>{
 if rows.is_empty()||rows.iter().any(|r|r.x.len()!=d||r.x.iter().chain(r.y.iter()).any(|v|!v.is_finite())){return Err("bad ridge data".into())}
 let n=rows.len() as f64;let mut mx=vec![0.;d];let mut my=[0.;24];
 for r in rows{for (m,x) in mx.iter_mut().zip(&r.x){*m+=x/n;}for j in 0..24{my[j]+=r.y[j]/n;}}
 let mut a=vec![0.;d*d];let mut b=vec![0.;d*24];let mut x=vec![0.;d];
 for r in rows{if Instant::now()>=deadline{return Err("ridge deadline".into())}
  for i in 0..d{x[i]=r.x[i]-mx[i];}
  for i in 0..d{let xi=x[i]/n;for j in 0..=i{a[i*d+j]+=xi*x[j];}for j in 0..24{b[i*24+j]+=xi*(r.y[j]-my[j]);}}
 }
 for i in 0..d{a[i*d+i]+=0.01;}
 for i in 0..d{for j in 0..=i{let mut v=a[i*d+j];for k in 0..j{v-=a[i*d+k]*a[j*d+k];}if i==j{if !v.is_finite()||v<=0.{return Err("ridge pivot".into())}a[i*d+i]=v.sqrt();}else{a[i*d+j]=v/a[j*d+j];}}}
 for i in 0..d{for j in 0..24{let mut v=b[i*24+j];for k in 0..i{v-=a[i*d+k]*b[k*24+j];}b[i*24+j]=v/a[i*d+i];}}
 for i in (0..d).rev(){for j in 0..24{let mut v=b[i*24+j];for k in i+1..d{v-=a[k*d+i]*b[k*24+j];}b[i*24+j]=v/a[i*d+i];}}
 for j in 0..24{for i in 0..d{my[j]-=mx[i]*b[i*24+j];}}b.extend(my);
 if Instant::now()>=deadline||b.iter().any(|v|!v.is_finite()){return Err("ridge invalid or late".into())}Ok(b)
}
pub fn ridge_predict(w:&[f64],x:&[f64])->[f64;24]{let d=x.len();std::array::from_fn(|j|w[d*24+j]+(0..d).map(|i|w[i*24+j]*x[i]).sum::<f64>())}
pub fn mlp(rows:&[Row],d:usize,deadline:Instant)->Result<Dense,String>{
 let h=match d{80=>64,122=>46,222=>27,_=>return Err("bad width".into())};
 if rows.is_empty()||rows.iter().any(|r|r.x.len()!=d||r.x.iter().chain(r.y.iter()).any(|v|!v.is_finite())){return Err("bad MLP data".into())}
 let mut m=Dense::new(&[d,h,24],42);let mut opt=Adam::new(m.parameters(),0.001);let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=42u64;
 for epoch in 1..=12{for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
  let mut loss=0.;for &i in &order{if Instant::now()>=deadline{return Err("MLP deadline".into())}let r=&rows[i];loss+=m.adam_step_clipped(&r.x,&r.y,&mut opt,5.);}
  if !loss.is_finite(){return Err("MLP loss".into())}println!("epoch,{epoch},{:.9}",loss/rows.len() as f64);
 }if !m.finite(){return Err("MLP weights".into())}Ok(m)
}
#[cfg(test)]
mod tests{use super::*;use std::time::Duration;
 #[test]fn ridge_analytic(){let rows=vec![Row{x:vec![-1.],y:[1.;24]},Row{x:vec![1.],y:[5.;24]}];let w=ridge(&rows,1,Instant::now()+Duration::from_secs(3)).unwrap();assert!((ridge_predict(&w,&[1.])[0]-(3.+2./1.01)).abs()<1e-10);}
 #[test]fn mlp_dimensions(){for d in [80,122,222]{let rows=vec![Row{x:vec![0.;d],y:[0.;24]}];let m=mlp(&rows,d,Instant::now()+Duration::from_secs(3)).unwrap();assert_eq!(m.parameters(),match d{80=>6744,122=>6786,_=>6693});}}
}
