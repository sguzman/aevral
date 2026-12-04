//! One locked development recipe/station per invocation. No assessment years.
use aevral::{c024_features::{Track,HistoryScales},c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,DenseControl},c024_ridge::Ridge,c024_tokens::Recipe,c024_transformer_model::TransformerAdapter,features::tournament::{self,deploy,station::ConflictPolicy,Incumbent,Predictor},weather::{self,Station},c024_score};
use aevral::c024_mixer::{MixerAdapter,Recipe as MixerRecipe};
use aevral::c024_timemixer::{TimeMixerAdapter,Recipe as TimeMixerRecipe};
use aevral::c024_timesnet::{TimesNetAdapter,Recipe as TimesNetRecipe};
use aevral::c024_fits::{FitsAdapter,Recipe as FitsRecipe};
use aevral::c024_mamba::{MambaAdapter,Recipe as MambaRecipe};
use aevral::c024_s4d::{S4dAdapter,Recipe as S4dRecipe};
use aevral::c024_moderntcn::{ModernTcnAdapter,Recipe as ModernTcnRecipe};
use std::{path::PathBuf,io::{Write,BufWriter,BufReader},fs::File,time::{Duration,Instant}};
fn run()->Result<(),String>{
 let args:Vec<_>=std::env::args().collect();
 if args.len()!=17{return Err("usage: c024_dev ICAO model output-dir frozen-probe-log 12 annual files".into())}
 let id=&args[1];let model=args[2].as_str();let out=PathBuf::from(&args[3]);
 let (provider,policy)=match id.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed),"KORD"=>("ORD",ConflictPolicy::GlobalPilot),_=>return Err("development station not locked".into())};
 let track=match model{"FI-A"|"TN-A"|"TM-A"|"IT-A"|"dense-A"|"ridge-A"|"incumbent"|"persistence"|"daily"=>Track::A,"MB-B"|"SD-B"|"MC-B"|"FI-B"|"TN-B"|"MM-B"|"TM-B"|"IT-B"|"PT-B"|"dense-B"|"ridge-B"=>Track::B,"MB-C"|"SD-C"|"MC-C"|"MM-C"|"PT-C"|"dense-C"|"ridge-C"=>Track::C,_=>return Err("unknown locked model".into())};
 let recipe=match model{"IT-A"=>Some(Recipe::ItA),"IT-B"=>Some(Recipe::ItB),"PT-B"=>Some(Recipe::PtB),"PT-C"=>Some(Recipe::PtC),_=>None};
 let mixer=match model{"TM-A"=>Some(MixerRecipe::TmA),"TM-B"=>Some(MixerRecipe::TmB),_=>None};
 let selective=match model{"MB-B"=>Some(MambaRecipe::MbB),"MB-C"=>Some(MambaRecipe::MbC),_=>None};
 let ssm=match model{"SD-B"=>Some(S4dRecipe::SdB),"SD-C"=>Some(S4dRecipe::SdC),_=>None};
 let convolutional=match model{"MC-B"=>Some(ModernTcnRecipe::McB),"MC-C"=>Some(ModernTcnRecipe::McC),_=>None};
 let spectral=match model{"FI-A"=>Some(FitsRecipe::FiA),"FI-B"=>Some(FitsRecipe::FiB),_=>None};
 let periodic=match model{"TN-A"=>Some(TimesNetRecipe::TnA),"TN-B"=>Some(TimesNetRecipe::TnB),_=>None};
 let multiscale=match model{"MM-B"=>Some(TimeMixerRecipe::MmB),"MM-C"=>Some(TimeMixerRecipe::MmC),_=>None};
 let paths:Vec<PathBuf>=args[5..].iter().map(PathBuf::from).collect();
 let first=weather::minute("2015-01-01 00:00")?+60;let cutoff=weather::minute("2024-01-01 00:00")?;let end=weather::minute("2025-01-01 00:00")?;
 let frozen=std::fs::read_to_string(&args[4]).map_err(|e|e.to_string())?;
 let (data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,end-60,policy)?;
 let sources:Vec<_>=hashes.iter().map(|h|format!("source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>())).collect();
 let expected:Vec<_>=frozen.lines().filter(|l|l.starts_with("source,")).collect();
 if sources.iter().map(String::as_str).collect::<Vec<_>>()!=expected{return Err("source fingerprint mismatch".into())}
 let (train,a)=tournament::prepare_training(&data.bins,first,cutoff)?;
 let eval=deploy::evaluation(&data,cutoff,end,a)?;
 if train.len()<8192{return Err("insufficient training".into())}
 let indices:Vec<_>=(0..8192).map(|i|i*(train.len()-1)/8191).collect();
 let origins:Vec<_>=indices.iter().map(|&i|train[i].input.origin).collect();
 let selected:Vec<_>=origins.iter().map(|o|format!("selected,{id},{o}")).collect();
 if selected.iter().map(String::as_str).collect::<Vec<_>>()!=frozen.lines().filter(|l|l.starts_with("selected,")).collect::<Vec<_>>()||!frozen.lines().any(|l|l==format!("cohort,{id},{},8192,{}",train.len(),eval.len())){return Err("frozen cohort mismatch".into())}
 let history=if track==Track::A{None}else{Some(HistoryScales::fit(&data,&data.station,track,cutoff,&origins)?)};
 let encode=|x:&tournament::OriginInput|->Result<Input,String>{Ok(Input{origin:x.origin,values:match &history{Some(s)=>s.encode(&data,x.origin)?,None=>x.x.to_vec()}})};
 let v=a.values();let scale=TargetScale::new(v[0],v[1])?;
 let io=|e:std::io::Error|e.to_string();
 std::fs::create_dir(&out).map_err(io)?;
 let mut meta=File::create(out.join("metadata.txt")).map_err(io)?;
 writeln!(meta,"station={id}\nmodel={model}\ntrack={track:?}\ncutoff={cutoff}\nend={end}\nseed=42\nfull_train={}\nselected_train=8192\neval={}\na_scales={v:?}",train.len(),eval.len()).map_err(io)?;
 for s in &sources{writeln!(meta,"{s}").map_err(io)?;}
 if let Some(s)=&history{for (j,m) in s.moments.iter().enumerate(){writeln!(meta,"history_scale,{j},{},{:.17},{:.17}",m.n,m.mean,m.sd()).map_err(io)?;}}
 let now=Instant::now();let cfg=FitConfig{seed:42,epochs:12,time_limit:Duration::from_secs(1800)};
 let mut fitted:Option<Box<dyn ModelAdapter>>=None;let mut incumbent=None;
 if model=="incumbent"{
  let m=Incumbent::fit(&train,v[0],v[1],42)?;let b=m.model_bytes()?;incumbent=Some(Incumbent::from_model_bytes(&b,v[0],v[1])?);std::fs::write(out.join("model.bin"),b).map_err(io)?;
 }else if model!="daily"&&model!="persistence"{
  let rows=indices.iter().map(|&i|Ok(TrainRow{input:encode(&train[i].input)?,target:train[i].normalized_target})).collect::<Result<Vec<_>,String>>()?;
  let m:Box<dyn ModelAdapter>=if let Some(r)=recipe{Box::new(TransformerAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=selective{Box::new(MambaAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=ssm{Box::new(S4dAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=convolutional{Box::new(ModernTcnAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=spectral{Box::new(FitsAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=periodic{Box::new(TimesNetAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=multiscale{Box::new(TimeMixerAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if let Some(r)=mixer{Box::new(MixerAdapter::fit(r,cutoff,scale,&rows,cfg)?)}else if model.starts_with("dense-"){Box::new(DenseControl::fit(track,cutoff,scale,&rows,cfg)?)}else{Box::new(Ridge::fit(track,cutoff,scale,&rows,cfg.time_limit)?)};
  let b=m.save()?;let restored:Box<dyn ModelAdapter>=if let Some(r)=recipe{Box::new(TransformerAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=selective{Box::new(MambaAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=ssm{Box::new(S4dAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=convolutional{Box::new(ModernTcnAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=spectral{Box::new(FitsAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=periodic{Box::new(TimesNetAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=multiscale{Box::new(TimeMixerAdapter::load(&b,r,cutoff,scale)?)}else if let Some(r)=mixer{Box::new(MixerAdapter::load(&b,r,cutoff,scale)?)}else if model.starts_with("dense-"){Box::new(DenseControl::load(&b,track,cutoff,scale)?)}else{Box::new(Ridge::load(&b,track,cutoff,scale)?)};
  let sample=encode(&eval[0].input)?;if m.predict(&sample)?.point!=restored.predict(&sample)?.point||b!=restored.save()?{return Err("model reload mismatch".into())}
  writeln!(meta,"parameters={}",m.parameters()).map_err(io)?;std::fs::write(out.join("model.bin"),b).map_err(io)?;fitted=Some(restored);
 }
 writeln!(meta,"fit_seconds={:.9}",now.elapsed().as_secs_f64()).map_err(io)?;
 let p=out.join("predictions.csv");let mut w=BufWriter::new(File::create(&p).map_err(io)?);
 writeln!(w,"origin,lead,target_c,prediction_c").map_err(io)?;
 for r in &eval{
  let point=if let Some(m)=&fitted{m.predict(&encode(&r.input)?)?.point}else if let Some(m)=&incumbent{m.predict(&r.input)}else if model=="daily"{r.input.recent}else{[r.input.recent[23];24]};
  for h in 0..24{writeln!(w,"{},{},{},{}",r.input.origin,h+1,r.target[h],point[h]).map_err(io)?;}
 }
 w.flush().map_err(io)?;
 let rows=c024_score::read(BufReader::new(File::open(p).map_err(io)?))?;let metrics=c024_score::score(&rows)?;
 let mut w=File::create(out.join("metrics.csv")).map_err(io)?;
 writeln!(w,"lead,n,mae,rmse,bias").map_err(io)?;
 for (h,m) in metrics.iter().enumerate(){writeln!(w,"{h},{},{:.12},{:.12},{:.12}",m.n,m.mae(),m.rmse(),m.bias()).map_err(io)?;}
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
