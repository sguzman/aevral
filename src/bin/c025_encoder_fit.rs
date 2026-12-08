//! S04 development-only learned spatial encoder training runner.
use aevral::{c025_encoder::{Encoder,Kind},c025_tiles,adam::Adam,features::tournament::{self,deploy,station::ConflictPolicy},weather::{self,Station}};
use std::{io::{Write,BufWriter,BufRead,BufReader},path::PathBuf,time::{Instant,Duration},collections::BTreeMap};
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=11{return Err("usage: c025_encoder_fit site encoder kind features.csv out four annual files tiles.bin".into())}
 let site=&a[1];let family=&a[2];let track=&a[3];
 let (provider,policy,counts)=match site.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed,(23139,7730)),"KORD"=>("ORD",ConflictPolicy::GlobalPilot,(24496,8177)),_=>return Err("site".into())};
 let d=122usize;let kind=Kind::parse(track)?;
 if family!="encoder"{return Err("family".into())}
 let paths:Vec<PathBuf>=a[6..10].iter().map(PathBuf::from).collect();
 if paths.len()!=4{return Err("four annual files required".into())}
 let first=weather::minute("2021-01-01 00:00")?+60;
 let fold=tournament::Fold::retrospective("2024")?;
 let (data,_)=deploy::load_verified(Station::new(provider)?,&paths,first,fold.end-60,policy)?;
 let (tr,scales)=tournament::prepare_training(&data.bins,first,fold.start)?;
 let ev=deploy::evaluation(&data,fold.start,fold.end,scales)?;
 let (mean,sd)=(scales.values()[0],scales.values()[1]);
 if (tr.len(),ev.len())!=counts{return Err("station cohort mismatch".into())}
 let mut grid=BTreeMap::new();
 let file=std::fs::File::open(&a[4]).map_err(|e|e.to_string())?;
 let mut lines=BufReader::new(file).lines();
 let mut header=vec!["station".to_string(),"partition".into(),"origin".into()];header.extend((0..42).map(|j|format!("b{j:02}")));header.extend((0..100).map(|j|format!("c{j:02}")));
 if lines.next().ok_or("header")?.map_err(|e|e.to_string())?!=header.join(","){return Err("feature header".into())}
 for line in lines{let l=line.map_err(|e|e.to_string())?;let mut p=l.split(',');if p.next()!=Some(site.as_str()){return Err("site mismatch".into())}let part=p.next().ok_or("partition")?;if part=="2025"{break}if !["train","2024"].contains(&part){return Err("partition".into())}
 let o=p.next().ok_or("origin")?.parse::<i64>().map_err(|e|e.to_string())?;
 let x=p.map(|x|x.parse::<f64>().map_err(|e|e.to_string())).collect::<Result<Vec<_>,_>>()?;
 if x.len()!=142||x.iter().any(|v|!v.is_finite())||grid.insert(o,(part.to_owned(),x)).is_some(){return Err("grid row".into())}}
 if grid.len()!=counts.0+counts.1{return Err("grid cohort mismatch".into())}
 let mut mu=vec![0.;d-80];let mut m2=vec![0.;d-80];
 for(i,r)in tr.iter().enumerate(){let (p,x)=grid.get(&r.input.origin).ok_or("missing train grid")?;if p!="train"||r.input.origin+1440>=fold.start{return Err("train cutoff".into())}
 for j in 0..d-80{let delta=x[j]-mu[j];mu[j]+=delta/(i+1)as f64;m2[j]+=delta*(x[j]-mu[j]);}}
 let sigma:Vec<_>=m2.iter().map(|v|if *v<=0.{1.}else{(v/tr.len() as f64).sqrt()}).collect();
 let encode=|o:i64,x:&[f64],part:&str|->Result<Vec<f64>,String>{let (p,g)=grid.get(&o).ok_or("missing grid")?;if p!=part{return Err("partition mismatch".into())}let mut v=x.to_vec();v.extend((0..d-80).map(|j|(g[j]-mu[j])/sigma[j]));if v.len()!=d||v.iter().any(|v|!v.is_finite()){return Err("nonfinite input".into())}Ok(v)};
 // Hourly records are fixed-size and carry explicit UTC minute keys.
 let raw=std::fs::read(&a[10]).map_err(|e|e.to_string())?;
 let nt=43872usize;let t0=weather::minute("2014-10-01 00:00")?+54768*60;
 if raw.len()!=nt*c025_tiles::RECORD_BYTES{return Err("tile archive length".into())}
 let mut tile=Vec::with_capacity(nt);
 for(i,rec)in raw.chunks_exact(c025_tiles::RECORD_BYTES).enumerate(){
  let ts=i64::from_le_bytes(rec[..8].try_into().unwrap());if ts!=t0+i as i64*60{return Err("tile timestamp".into())}
  // Do not decode any 2025 frames during development.
  if ts>=fold.end{break}
  let v:[f32;150]=std::array::from_fn(|j|f32::from_le_bytes(rec[8+j*4..12+j*4].try_into().unwrap()));
  if v.iter().any(|x|!x.is_finite()){return Err("nonfinite tiles".into())}tile.push(v);
 }
 let fetch=|o:i64|->Result<[f64;600],String>{let k=c025_tiles::lag_indices(o,t0,tile.len())?;Ok(std::array::from_fn(|i|tile[k[i/150]][i%150] as f64))};
 let(mut tmu,mut tm2,mut tn)=([0.;24],[0.;24],[0usize;24]);
 for r in &tr{let v=fetch(r.input.origin)?;for j in 0..600{let g=j/25;tn[g]+=1;let delta=v[j]-tmu[g];tmu[g]+=delta/tn[g] as f64;tm2[g]+=delta*(v[j]-tmu[g]);}}
 if tn.iter().any(|n|*n!=tr.len()*25){return Err("tile moment count".into())}
 let tsd:[f64;24]=std::array::from_fn(|j|if tm2[j]<=0.{1.}else{(tm2[j]/tn[j] as f64).sqrt()});
 if tmu.iter().chain(tsd.iter()).any(|v|!v.is_finite()){return Err("tile moment invalid".into())}
 let normalize=|o:i64|->Result<[f64;600],String>{let mut v=fetch(o)?;for j in 0..600{v[j]=(v[j]-tmu[j/25])/tsd[j/25];}if v.iter().any(|x|!x.is_finite()){return Err("invalid normalized tiles".into())}Ok(v)};
 // Match all keys and construct all train rows before updating weights.
 let rows=tr.iter().map(|r|Ok((encode(r.input.origin,&r.input.x,"train")?,normalize(r.input.origin)?,r.normalized_target))).collect::<Result<Vec<_>,String>>()?;
 for r in &ev{encode(r.input.origin,&r.input.x,"2024")?;normalize(r.input.origin)?;}
 let out=PathBuf::from(&a[5]);std::fs::create_dir_all(&out).map_err(|e|e.to_string())?;
 let mut scale=BufWriter::new(std::fs::File::create(out.join("scales.csv")).map_err(|e|e.to_string())?);
 writeln!(scale,"station_scales,{}",scales.values().iter().map(|v|format!("{v:.17}")).collect::<Vec<_>>().join(",")).map_err(|e|e.to_string())?;
 for j in 0..mu.len(){writeln!(scale,"grid,{j},{:.17},{:.17}",mu[j],sigma[j]).map_err(|e|e.to_string())?;}for j in 0..24{writeln!(scale,"tile,{j},{:.17},{:.17},{}",tmu[j],tsd[j],tn[j]).map_err(|e|e.to_string())?;}scale.flush().map_err(|e|e.to_string())?;
 let deadline=Instant::now()+Duration::from_secs(1500);
 let mut model=Encoder::new(kind,42);let params=model.parameters();let mut opt=Adam::new(params,0.001);let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=42u64;
 for epoch in 1..=12{for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
  let mut loss=0.;for &i in &order{if Instant::now()>=deadline{return Err("encoder deadline".into())}let (b,t,y)=&rows[i];loss+=model.step(b,t,y,&mut opt)?;}
  if !loss.is_finite(){return Err("epoch loss".into())}println!("epoch,{epoch},{:.9}",loss/rows.len() as f64);
 }
 let bytes=model.to_bytes()?;let restored=Encoder::from_bytes(&bytes,kind)?;
 if model.predict(&rows[0].0,&rows[0].1)!=restored.predict(&rows[0].0,&rows[0].1){return Err("reload parity".into())}
 // Emit successful fit before any subsequent scoring or persistence can fail.
 println!("fit_success,{site},{family},{track},{params},{}",rows.len());
 std::fs::write(out.join("fit-success.txt"),format!("{site},{family},{track},{params},{}\n",rows.len())).map_err(|e|e.to_string())?;
 std::fs::write(out.join("model.bin"),bytes).map_err(|e|e.to_string())?;
 let mut w=BufWriter::new(std::fs::File::create(out.join("predictions.csv")).map_err(|e|e.to_string())?);
 writeln!(w,"station,family,track,origin,lead,target_c,prediction_c").map_err(|e|e.to_string())?;
 let(mut abs,mut sq,mut bias,mut n)=(0.,0.,0.,0usize);
 for r in &ev{let x=encode(r.input.origin,&r.input.x,"2024")?;let t=normalize(r.input.origin)?;let p=restored.predict(&x,&t);for j in 0..24{let v=p[j]*sd+mean;let e=v-r.target[j];if !e.is_finite(){return Err("nonfinite prediction".into())}abs+=e.abs();sq+=e*e;bias+=e;n+=1;writeln!(w,"{site},{family},{track},{},{},{:.17},{:.17}",r.input.origin,j+1,r.target[j],v).map_err(|e|e.to_string())?;}}
 w.flush().map_err(|e|e.to_string())?;let z=n as f64;
 let summary=format!("station,family,track,train,origins,parameters,mae,rmse,bias\n{site},{family},{track},{},{},{params},{:.9},{:.9},{:.9}\n",rows.len(),ev.len(),abs/z,(sq/z).sqrt(),bias/z);
 std::fs::write(out.join("summary.csv"),&summary).map_err(|e|e.to_string())?;print!("{summary}");Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
