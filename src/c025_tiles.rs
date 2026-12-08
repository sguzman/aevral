//! Frozen S04 tile extraction: variable-major 5x5 nonoverlapping tile means
//! minus native center, native row order (northing decreases with row).
pub const TILE_VALUES:usize=150;
pub const RECORD_BYTES:usize=8+4*TILE_VALUES;
pub fn tiles(p:&[&[f32];6])->Result<[f32;TILE_VALUES],String>{
 let mut out=[0.;TILE_VALUES];
 for (v,patch) in p.iter().enumerate(){
  if patch.len()!=625||patch.iter().any(|x|!x.is_finite()){return Err("invalid tile source".into())}
  let center=patch[312] as f64;
  for y in 0..5{for x in 0..5{
   let mut sum=0.;for j in 0..5{for i in 0..5{sum+=patch[(y*5+j)*25+x*5+i] as f64;}}
   let value=(sum/25.-center) as f32;if !value.is_finite(){return Err("nonfinite tile".into())}
   out[v*25+y*5+x]=value;
  }}
 }
 Ok(out)
}
pub fn lag_indices(origin:i64,first:i64,n:usize)->Result<[usize;4],String>{
 if origin%60!=0||first%60!=0{return Err("off-hour tile key".into())}
 let mut out=[0;4];
 for(i,lag) in [6i64,12,24,48].iter().enumerate(){
  let t=origin.checked_sub(lag*60).and_then(|v|v.checked_sub(first)).ok_or("tile key overflow")?;
  let k=usize::try_from(t/60).map_err(|_|"before tile archive")?;
  if t<0||t%60!=0||k>=n{return Err("missing lag tile".into())}out[i]=k;
 }Ok(out)
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn constant(){let p=[7.;625];assert_eq!(tiles(&[&p;6]).unwrap(),[0.;150]);}
 #[test]fn orientation_and_channels(){let mut p=[0.;625];for y in 0..25{for x in 0..25{p[y*25+x]=(x as f32)+10.*y as f32;}}
 let q=[42.;625];let t=tiles(&[&p,&q,&p,&q,&q,&q]).unwrap();assert_eq!(t[0],-110.);assert_eq!(t[12],0.);assert_eq!(t[24],110.);assert_eq!(t[4],-90.);assert_eq!(t[20],90.);assert_eq!(t[25],0.);assert_eq!(t[50],-110.);}
 #[test]fn exact_lags(){assert_eq!(lag_indices(6000,0,101).unwrap(),[94,88,76,52]);assert!(lag_indices(6001,0,101).is_err());assert!(lag_indices(60,0,101).is_err());assert!(lag_indices(6000,0,94).is_err());}
 #[test]fn rejects_nonfinite(){let mut p=[0.;625];p[3]=f32::NAN;assert!(tiles(&[&p;6]).is_err());assert!(tiles(&[&p[..1];6]).is_err());}
}
