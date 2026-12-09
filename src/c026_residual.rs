//! C026 fixed residual correction primitives; all fits use training rows only.
use std::f64::consts::TAU;
#[derive(Clone,Copy,Debug)]
pub struct Row{pub origin:i64,pub horizon:usize,pub forecast:f64,pub last:f64,pub target:f64}
fn features(r:Row)->[f64;9]{
 let t=r.origin+60*r.horizon as i64;
 let hour=TAU*t.rem_euclid(1440) as f64/1440.;
 let year=TAU*t as f64/(365.2425*1440.);
 [1.,r.horizon as f64/24.,r.forecast/20.,r.last/20.,(r.forecast-r.last)/20.,hour.sin(),hour.cos(),year.sin(),year.cos()]
}
fn valid(r:Row)->bool{(1..=24).contains(&r.horizon)&&r.origin%60==0&&[r.forecast,r.last,r.target].iter().all(|v|v.is_finite())}
pub fn bias(rows:&[Row])->Result<([f64;24],[usize;24]),String>{
 if rows.is_empty()||rows.iter().any(|r|!valid(*r)){return Err("invalid bias training rows".into())}
 let(mut sums,mut counts)=([0.;24],[0usize;24]);
 for r in rows{let j=r.horizon-1;sums[j]+=r.target-r.forecast;counts[j]+=1;}
 let mean=sums.iter().sum::<f64>()/rows.len() as f64;
 let b=std::array::from_fn(|j|if counts[j]>0{sums[j]/counts[j] as f64}else{mean});
 if b.iter().any(|v|!v.is_finite()){return Err("invalid bias parameters".into())}
 Ok((b,counts))
}
pub fn ridge(rows:&[Row])->Result<[f64;9],String>{
 if rows.is_empty()||rows.iter().any(|r|!valid(*r)){return Err("invalid ridge training rows".into())}
 let(mut a,mut b)=([[0.;9];9],[0.;9]);let n=rows.len() as f64;
 for &r in rows{let x=features(r);let y=r.target-r.forecast;
  for i in 0..9{b[i]+=x[i]*y/n;for j in 0..=i{a[i][j]+=x[i]*x[j]/n;}}
 }
 for i in 1..9{a[i][i]+=0.01;}
 for i in 0..9{for j in 0..=i{let mut v=a[i][j];for k in 0..j{v-=a[i][k]*a[j][k];}
  if i==j{if !v.is_finite()||v<=0.{return Err("ridge pivot".into())}a[i][j]=v.sqrt();}else{a[i][j]=v/a[j][j];}
 }}
 for i in 0..9{let mut v=b[i];for j in 0..i{v-=a[i][j]*b[j];}b[i]=v/a[i][i];}
 for i in (0..9).rev(){let mut v=b[i];for j in i+1..9{v-=a[j][i]*b[j];}b[i]=v/a[i][i];}
 if b.iter().any(|v|!v.is_finite()){return Err("invalid ridge parameters".into())}Ok(b)
}
pub fn predict_bias(b:&[f64;24],r:Row)->f64{r.forecast+b[r.horizon-1]}
pub fn predict_ridge(b:&[f64;9],r:Row)->f64{r.forecast+features(r).iter().zip(b).map(|(x,w)|x*w).sum::<f64>()}
#[cfg(test)]
mod tests{use super::*;
 #[test]fn constant_residual(){let rows:Vec<_>=(1..=24).map(|h|Row{origin:0,horizon:h,forecast:h as f64,last:8.,target:h as f64+2.}).collect();let (b,c)=bias(&rows).unwrap();let w=ridge(&rows).unwrap();assert_eq!(c,[1;24]);for r in rows{assert!((predict_bias(&b,r)-r.target).abs()<1e-12);assert!((predict_ridge(&w,r)-r.target).abs()<1e-9);}}
 #[test]fn missing_horizon_fallback(){let r=Row{origin:0,horizon:1,forecast:4.,last:3.,target:7.};let (b,c)=bias(&[r]).unwrap();assert_eq!(b,[3.;24]);assert_eq!(c[1],0);}
 #[test]fn invalid_rows(){assert!(ridge(&[]).is_err());assert!(bias(&[Row{origin:0,horizon:0,forecast:0.,last:0.,target:0.}]).is_err());}
}
