//! Target-free inference from a C021 locked finalist artifact and 168 reported loads.
use aevral::{electricity::{Grid,Hour},electricity_fit::{self,Scale,Learned},weather};
use std::{fs,io::{BufRead,BufReader},path::Path,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a=std::env::args().collect::<Vec<_>>();
 if a.len()!=5{return Err("usage: electricity_predict RECIPE MODEL_DIR 'YYYY-MM-DD HH:00' HISTORY.csv".into())}
 let r=electricity_fit::recipe(&a[1])?;
 if !["L01","L02","T03"].contains(&r.id){return Err("not a frozen C021 finalist".into())}
 let dir=Path::new(&a[2]);let origin=weather::minute(&a[3])?;
 if origin.rem_euclid(60)!=0||origin<weather::minute("2024-01-01 00:00")?-60{return Err("origin must be a whole UTC hour with first target in 2024 or later".into())}
 let fit=fs::read_to_string(dir.join("fit.csv"))?;
 let fields=fit.lines().nth(1).ok_or("missing fit metadata")?.split(',').collect::<Vec<_>>();
 if fields.len()!=9||fields[0]!=r.id||fields[1]!=r.width.to_string()||fields[2]!=r.residual.to_string()||fields[3]!="0"||fields[4]!="42"||fields[5]!="68291"||fields[8]!="true"{return Err("not the locked refit for this recipe".into())}
 let sc=fs::read_to_string(dir.join("scale.csv"))?;
 let mut lines=sc.lines();if lines.next()!=Some("n,mean,sd"){return Err("bad scale header".into())}
 let s=lines.next().ok_or("missing scale")?.split(',').collect::<Vec<_>>();
 if s.len()!=3||lines.next().is_some(){return Err("bad scale shape".into())}
 let scale=Scale{n:s[0].parse()?,mean:s[1].parse()?,sd:s[2].parse()?};
 if scale.n==0||!scale.mean.is_finite()||!scale.sd.is_finite()||scale.sd<=0.{return Err("bad scale values".into())}
 let mut lines=BufReader::new(fs::File::open(&a[4])?).lines();
 if lines.next().transpose()?.as_deref()!=Some("utc_end,demand_mw"){return Err("expected utc_end,demand_mw header".into())}
 let start=origin-169*60;let mut hours=Vec::new();
 for line in lines{let l=line?;let p=l.split(',').collect::<Vec<_>>();
  if p.len()!=2||hours.len()>=168||weather::minute(p[0])?!=start+hours.len()as i64*60{return Err("history must be 168 consecutive UTC hours ending origin-2h".into())}
  let v=p[1].parse::<f64>()?;if !v.is_finite()||v<=0.{return Err("invalid reported demand".into())}
  hours.push(Hour{demand:Some(v),operator:None});
 }
 if hours.len()!=168{return Err("history must have exactly 168 reported hours".into())}
 // The unavailable t-1 and t slots are never filled with observations.
 hours.extend([Hour{demand:None,operator:None};2]);
 let grid=Grid{start,hours};let i=169;
 let x=scale.x(&grid,i,r);let raw=if r.id=="T03"{
  let scratch=std::env::current_dir()?.join(format!(".aevral-c021-inference-{}",std::process::id()));
  aevral::electricity_boosting::predict_catboost(&[x],&dir.join("models"),&scratch,Instant::now())?[0]
 }else{Learned::reload(r,&fs::read(dir.join("model.bin"))?)?.predict(&x)};
 let p=scale.invert(raw,grid.daily(i),r);
 println!("origin_minute,lead,target_utc,prediction_mw");
 for(h,v)in p.into_iter().enumerate(){if !v.is_finite(){return Err("nonfinite prediction".into())}println!("{origin},{},{},{v:.17}",h+1,weather::format_minute(origin+(h+1)as i64*60)?);}
 Ok(())
}
