//! P09 independent P13 marginal score reconstruction; no fitting.
use aevral::c024_joint_input as input;
use std::{path::Path,fs};
const Q:[f64;9]=[0.025,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.975];
const C:[f64;4]=[0.5,0.8,0.9,0.95];
fn quantile(v:&[f64;99],p:f64)->f64{let z=99.*p;let k=if (z-z.round()).abs()<1e-10{z.round()}else{z.ceil()};v[(k as usize).clamp(1,99)-1]}
fn score(v:&[f64;99],y:f64)->[f64;22]{
 let mut out=[0.;22];
 // Sorted-support pairwise absolute difference via prefix sums.
 let mut sum=0.;let mut pairs=0.;for(i,&x)in v.iter().enumerate(){let z=x-y;pairs+=i as f64*z-sum;sum+=z;}
 out[0]=(v.iter().map(|x|(x-y).abs()).sum::<f64>()/99.-pairs/9801.).max(0.);
 for(i,p)in Q.into_iter().enumerate(){let e=y-quantile(v,p);out[i+1]=(p*e).max((p-1.)*e);}
 for(i,c)in C.into_iter().enumerate(){let lo=quantile(v,(1.-c)/2.);let hi=quantile(v,(1.+c)/2.);let width=hi-lo;let k=10+3*i;out[k]=f64::from(y>=lo&&y<=hi);out[k+1]=width;out[k+2]=width+2./(1.-c)*((lo-y).max(0.)+(y-hi).max(0.));}out
}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=6{return Err("usage: c024_probability_audit members calibration ensemble-output year station".into())}
 let root=Path::new(&a[1]);let ensemble=Path::new(&a[3]);let year=&a[4];let id=&a[5];
 let rows=input::load(root,id,year)?;let model=input::model(Path::new(&a[2]),id,year)?;
 let supports=input::supports(root,ensemble,id,year,&rows,&model)?;
 let mut totals=[[0.;22];25];let mut counts=[0usize;25];
 for(row,(support,_))in rows.iter().zip(&supports){for h in 0..24{let v=score(&support[h],row.target[h]);for k in [0,h+1]{counts[k]+=1;for(i,x)in v.iter().enumerate(){totals[k][i]+=x;}}}}
 let raw=fs::read_to_string(ensemble.join(format!("{id}-P13-probability.csv"))).map_err(|e|e.to_string())?;
 let mut lines=raw.lines();let header=lines.next().ok_or("missing header")?;let mut expected=vec!["station".to_string(),"year".into(),"lead".into(),"n".into(),"crps".into()];for q in Q{expected.push(format!("pinball_{q}"));}for c in C{expected.extend([format!("coverage_{c}"),format!("width_{c}"),format!("interval_score_{c}")]);}if header!=expected.join(","){return Err("probability header mismatch".into())}
 println!("{header},max_abs_difference");
 for h in 0..25{let line=lines.next().ok_or("missing metric row")?;let v:Vec<_>=line.split(',').collect();if v.len()!=26||v[0]!=id||v[1]!=year||v[2].parse::<usize>().ok()!=Some(h)||v[3].parse::<usize>().ok()!=Some(counts[h])||counts[h]==0{return Err("metric identity mismatch".into())}
 let mut delta=0f64;print!("{id},{year},{h},{}",counts[h]);for(i,x)in totals[h].iter().enumerate(){let new=x/counts[h]as f64;let old=v[i+4].parse::<f64>().map_err(|_|"bad archived score")?;let d=(old-new).abs();if !d.is_finite()||d>1e-9{return Err(format!("{id} {year} {h} {i}: {d}"))}delta=delta.max(d);print!(",{new:.12}");}println!(",{delta:.12}");
 }if lines.next().is_some(){return Err("extra probability rows".into())}Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn point(){let s=score(&[2.;99],3.);assert_eq!(s[0],1.);assert_eq!(s[10],0.);assert_eq!(s[11],0.);assert_eq!(s[12],4.);}#[test]fn direct_crps(){let v=std::array::from_fn(|i|i as f64/10.);let y=4.2;let a=v.iter().map(|x|(x-y).abs()).sum::<f64>()/99.;let b=v.iter().flat_map(|x|v.iter().map(move|z|(x-z).abs())).sum::<f64>()/19602.;assert!((score(&v,y)[0]-a+b).abs()<1e-12);}}
