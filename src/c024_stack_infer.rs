//! Frozen P07 stack serialization and inference, shared between calibration and assessment.
use crate::c024_stack::{self,Weights};
pub fn reload(bytes:&[u8],year:i64,recipe:&str)->Result<(f64,Vec<Weights>),String>{
 let mut r=bytes.strip_prefix(b"C024STACK\x01").ok_or("stack magic")?;
 fn take(r:&mut &[u8])->Result<[u8;8],String>{let v=r.get(..8).ok_or("truncated stack")?.try_into().unwrap();*r=&r[8..];Ok(v)}
 if i64::from_le_bytes(take(&mut r)?)!=year{return Err("stack cutoff mismatch".into())}
 let threshold=f64::from_le_bytes(take(&mut r)?);
 let n=u64::from_le_bytes(take(&mut r)?);
 let expected=match recipe{"stack-global"=>1,"stack-lead"=>24,"stack-spread-season"=>8,"stack-city-shrinkage"=>9,_=>return Err("unknown recipe".into())};
 if n!=expected||!threshold.is_finite()||threshold<0.||recipe!="stack-spread-season"&&threshold!=0.{return Err("invalid stack header".into())}
 let mut weights=Vec::new();
 for _ in 0..n{let mut w=[0.;10];for v in &mut w{*v=f64::from_le_bytes(take(&mut r)?);}c024_stack::predict(&w,&[0.;10])?;weights.push(w);}
 if !r.is_empty(){return Err("trailing stack bytes".into())}Ok((threshold,weights))
}
pub fn infer(recipe:&str,threshold:f64,w:&[Weights],p:&Weights,lead:usize,season:usize,spread:f64,site:usize)->Result<f64,String>{
 if !(1..=24).contains(&lead)||season>=4||site>=8||!spread.is_finite()||spread<0.{return Err("invalid inference coordinates".into())}
 let k=match recipe{"stack-global"=>0,"stack-lead"=>lead-1,"stack-spread-season"=>2*season+usize::from(spread>threshold),"stack-city-shrinkage"=>1+site,_=>return Err("unknown recipe".into())};
 c024_stack::predict(w.get(k).ok_or("missing block")?,p)
}
