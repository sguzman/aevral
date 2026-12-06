//! Frozen cohort export stays in Aevral; native inference stays in isolated locked workspace.
use std::{io::{BufRead,BufReader,Write,BufWriter},fs::File,path::Path,time::Instant};
use zsfm_chronos::{Chronos2Config,ChronosModel};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=std::env::args().collect();
 assert_eq!(a.len(),7,"config gguf history input output expected-count");
 let h:usize=a[3].parse()?;assert!([72,168].contains(&h));
 let expected:usize=a[6].parse()?;assert!(expected>=32);
 let cfg=Chronos2Config::from_json(&std::fs::read_to_string(&a[1])?)?;
 let model=ChronosModel::builder(Path::new(&a[2])).config_from(&cfg).build()?;
 let mut rows=Vec::new();
 for line in BufReader::new(File::open(&a[4])?).lines(){
  let line=line?;let v:Vec<_>=line.split(',').collect();assert_eq!(v.len(),1+h+24);
  let origin:i64=v[0].parse()?;
  assert!(rows.last().map_or(true,|(o,_,_)|origin>*o));
  let context=v[1..1+h].iter().map(|x|x.parse::<f32>()).collect::<Result<Vec<_>,_>>()?;
  let targets=v[1+h..].iter().map(|x|x.parse::<f64>()).collect::<Result<Vec<_>,_>>()?;
  assert!(context.iter().all(|x|x.is_finite())&&targets.iter().all(|x|x.is_finite()));
  rows.push((origin,context,targets));
 }
 assert_eq!(rows.len(),expected);
 let forecast=|context:&[f32]|->Result<Vec<Vec<f32>>,Box<dyn std::error::Error>>{
  let q=model.forecast(context,24)?;
  assert_eq!(q.len(),21);assert!(q.iter().all(|r|r.len()==24&&r.iter().all(|x|x.is_finite())));
  Ok(q)
 };
 let t=Instant::now();
 for i in 0..32{let j=i*(rows.len()-1)/31;std::hint::black_box(forecast(&rows[j].1)?);}
 let projected=2.*t.elapsed().as_secs_f64()*rows.len() as f64/32.;
 eprintln!("preflight,32,projected_seconds_2x,{projected}");
 assert!(projected<=1500.,"real-context projected runtime exceeds bound");
 let now=Instant::now();
 let mut w=BufWriter::new(File::create(&a[5])?);
 writeln!(w,"origin,lead,target_c,prediction_c,q01,q05,q10,q15,q20,q25,q30,q35,q40,q45,q50,q55,q60,q65,q70,q75,q80,q85,q90,q95,q99")?;
 for (origin,context,targets) in rows{
  assert!(now.elapsed().as_secs()<1700,"inference runtime guard");
  let q=forecast(&context)?;
  for j in 0..24{write!(w,"{origin},{},{},{}",j+1,targets[j],q[10][j])?;for r in &q{write!(w,",{}",r[j])?;}writeln!(w)?;}
 }
 w.flush()?;
 eprintln!("inference_seconds,{}",now.elapsed().as_secs_f64());
 Ok(())
}
