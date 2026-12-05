use std::{path::PathBuf,time::Instant};
use zsfm_hub::ModelFiles;
use zsfm_gguf::GGMLType;
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),4);
 let files=ModelFiles{config_json:PathBuf::from(&a[1]),safetensors_shards:vec![PathBuf::from(&a[2])]};
 let gguf=PathBuf::from(&a[3]);
 let t=Instant::now();
 #[cfg(feature="chronos")]
 let model={
 use zsfm_chronos::{Chronos2Config,ChronosModel,convert::{convert,ConvertOptions}};
 let cfg=Chronos2Config::from_json(&std::fs::read_to_string(&files.config_json)?)?;
 convert("amazon/chronos-2",&files,&cfg,&ConvertOptions{output_dtype:GGMLType::F32},&gguf)?;
 eprintln!("conversion_seconds={}",t.elapsed().as_secs_f64());
 ChronosModel::builder(&gguf).config_from(&cfg).build()?
 };
 #[cfg(feature="timesfm")]
 let model={
 use zsfm_timesfm::{TimesFMConfig,TimesFMModel,convert::{convert,ConvertOptions}};
 convert("google/timesfm-2.5-200m-pytorch",&files,&TimesFMConfig::new(),&ConvertOptions{output_dtype:GGMLType::F32},&gguf)?;
 eprintln!("conversion_seconds={}",t.elapsed().as_secs_f64());
 TimesFMModel::load(&gguf)?
 };
 eprintln!("load_and_conversion_seconds={}",t.elapsed().as_secs_f64());
 for n in [72usize,168]{let x:Vec<f32>=(0..n).map(|i|(15.+3.*(2.*std::f64::consts::PI*i as f64/24.).sin()+0.01*i as f64) as f32).collect();
 let t=Instant::now();let y=model.forecast(&x,24)?;
 eprintln!("forecast_seconds,{n},{}",t.elapsed().as_secs_f64());
 assert!(!y.is_empty()&&y.iter().all(|r|!r.is_empty()&&r.iter().all(|v|v.is_finite())));
 println!("shape,{n},{},{}",y.len(),y[0].len());
 for(i,row)in y.iter().enumerate(){for(j,v)in row.iter().enumerate(){println!("output,{n},{i},{j},{v:.9}");}}
 }
 Ok(())
}
