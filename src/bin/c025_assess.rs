//! Inference only: frozen model and scales, exact development replay before assessment.
use aevral::{c025_model,c025_encoder::{Encoder,Kind},c025_tiles,dense::Dense,features::tournament::{self,deploy,station::ConflictPolicy,OriginScales,Predictor},weather::{self,Station}};
use std::{collections::BTreeMap,io::{BufRead,BufReader,BufWriter,Write},path::PathBuf};
fn read(p:&std::path::Path)->Result<String,String>{std::fs::read_to_string(p).map_err(|e|e.to_string())}
fn number(s:&str)->Result<f64,String>{let x=s.parse::<f64>().map_err(|e|e.to_string())?;if !x.is_finite(){return Err("nonfinite number".into())}Ok(x)}
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();
 if a.len()!=15{return Err("usage: c025_assess site family track year features tiles model_dir output cohort five_station_files".into())}
 let(site,family,track,year)=(&a[1],&a[2],&a[3],&a[4]);
 let(provider,policy,train,n24,n25)=match site.as_str(){"KSEA"=>("SEA",ConflictPolicy::LegacyExposed,23139,7730,7998),"KORD"=>("ORD",ConflictPolicy::GlobalPilot,24496,8177,7712),_=>return Err("site".into())};
 let d=match(family.as_str(),track.as_str()){("ridge"|"mlp","A")|("incumbent","A")=>80,("ridge"|"mlp","B")|("encoder","flat"|"spatial"|"temporal")=>122,("ridge"|"mlp","C")=>222,_=>return Err("recipe".into())};
 let n=match year.as_str(){"2024"=>n24,"2025"=>n25,_=>return Err("year".into())};
 let model_dir=PathBuf::from(&a[7]);let out=PathBuf::from(&a[8]);
 let scale_text=read(&model_dir.join("scales.csv"))?;
 let mut lines=scale_text.lines();let mut station=lines.next().ok_or("station scales")?.split(',');
 if station.next()!=Some("station_scales"){return Err("station scale header".into())}
 let v=station.map(number).collect::<Result<Vec<_>,_>>()?;
 let scales=OriginScales::from_values(v.try_into().map_err(|_|"station scale length")?)?;
 let [mean,sd,..]=scales.values();
 let mut grid_scales=Vec::new();
 for j in 0..d-80{let p:Vec<_>=lines.next().ok_or("grid scale")?.split(',').collect();if p.len()!=4||p[0]!="grid"||p[1]!=j.to_string(){return Err("grid scale key".into())}let m=number(p[2])?;let s=number(p[3])?;if s<=0.{return Err("grid sd".into())}grid_scales.push((m,s));}
 let mut tile_scales=Vec::new();
 if family=="encoder"{for j in 0..24{let p:Vec<_>=lines.next().ok_or("tile scale")?.split(',').collect();if p.len()!=5||p[0]!="tile"||p[1]!=j.to_string()||p[4]!= (train*25).to_string(){return Err("tile scale key/count".into())}let m=number(p[2])?;let s=number(p[3])?;if s<=0.{return Err("tile sd".into())}tile_scales.push((m,s));}}
 if lines.next().is_some(){return Err("extra scales".into())}
 let bytes=std::fs::read(model_dir.join("model.bin")).map_err(|e|e.to_string())?;
 let (params,predict):(usize,Box<dyn Fn(&tournament::OriginInput,&[f64],&[f64])->Vec<f64>>)=match family.as_str(){
 "ridge"=>{if bytes.len()!=(d+1)*24*8{return Err("ridge shape".into())}let w:Vec<_>=bytes.chunks_exact(8).map(|b|f64::from_le_bytes(b.try_into().unwrap())).collect();if w.iter().any(|x|!x.is_finite()){return Err("ridge weights".into())} (w.len(),Box::new(move|_,x,_|c025_model::ridge_predict(&w,x).iter().map(|p|p*sd+mean).collect()))},
 "mlp"=>{let h=match d{80=>64,122=>46,222=>27,_=>unreachable!()};let m=Dense::from_bytes(&bytes,&[d,h,24])?;(m.parameters(),Box::new(move|_,x,_|m.predict(x).iter().map(|p|p*sd+mean).collect()))},
 "incumbent"=>{let m=tournament::Incumbent::from_model_bytes(&bytes,mean,sd)?;(6744,Box::new(move|r,_,_|m.predict(r).to_vec()))},
 "encoder"=>{let m=Encoder::from_bytes(&bytes,Kind::parse(track)?)?;(m.parameters(),Box::new(move|_,x,t|m.predict(x,t).iter().map(|p|p*sd+mean).collect()))},_=>unreachable!()};
 if read(&model_dir.join("fit-success.txt"))?.trim()!=format!("{site},{family},{track},{params},{train}"){return Err("frozen fit identity".into())}
 let paths:Vec<PathBuf>=a[10..].iter().take(if year=="2024"{4}else{5}).map(PathBuf::from).collect();
 let first=weather::minute("2021-01-01 00:00")?+60;let fold=tournament::Fold::retrospective(year)?;
 let(data,_)=deploy::load_verified(Station::new(provider)?,&paths,first,fold.end-60,policy)?;
 let rows=deploy::evaluation(&data,fold.start,fold.end,scales)?;
 let cohort=read(&PathBuf::from(&a[9]))?;let mut keys=Vec::new();
 if cohort.lines().next()!=Some("station,partition,origin_minutes_since_2000"){return Err("cohort header".into())}
 for l in cohort.lines().skip(1){let p:Vec<_>=l.split(',').collect();if p.len()!=3{return Err("cohort row".into())}if p[0]==site&&p[1]==year{keys.push(p[2].parse::<i64>().map_err(|e|e.to_string())?);}}
 if rows.len()!=n||keys.len()!=n||rows.iter().map(|r|r.input.origin).ne(keys.iter().copied()){return Err("assessment cohort mismatch".into())}
 let mut grid=BTreeMap::new();let mut gl=BufReader::new(std::fs::File::open(&a[5]).map_err(|e|e.to_string())?).lines();
 let mut header=vec!["station".to_string(),"partition".into(),"origin".into()];header.extend((0..42).map(|j|format!("b{j:02}")));header.extend((0..100).map(|j|format!("c{j:02}")));
 if gl.next().ok_or("features header")?.map_err(|e|e.to_string())?!=header.join(","){return Err("feature header".into())}
 for l in gl{let l=l.map_err(|e|e.to_string())?;let mut p=l.split(',');if p.next()!=Some(site.as_str()){return Err("feature station".into())}let part=p.next().ok_or("feature partition")?;if year=="2024"&&part=="2025"{break}if part!=year{continue}let o=p.next().ok_or("feature origin")?.parse::<i64>().map_err(|e|e.to_string())?;let v=p.map(number).collect::<Result<Vec<_>,_>>()?;if v.len()!=142||grid.insert(o,v).is_some(){return Err("feature row".into())}}
 if grid.len()!=n||grid.keys().copied().ne(keys.iter().copied()){return Err("feature cohort mismatch".into())}
 let t0=weather::minute("2014-10-01 00:00")?+54768*60;let mut tiles=Vec::new();
 if family=="encoder"{let raw=std::fs::read(&a[6]).map_err(|e|e.to_string())?;if raw.len()!=43872*c025_tiles::RECORD_BYTES{return Err("tile archive length".into())}
 for(i,rec)in raw.chunks_exact(c025_tiles::RECORD_BYTES).enumerate(){let ts=i64::from_le_bytes(rec[..8].try_into().unwrap());if ts!=t0+i as i64*60{return Err("tile timestamp".into())}if ts>=fold.end{break}let v:[f32;150]=std::array::from_fn(|j|f32::from_le_bytes(rec[8+j*4..12+j*4].try_into().unwrap()));if v.iter().any(|x|!x.is_finite()){return Err("tile values".into())}tiles.push(v);}}
 let mut replay=if year=="2024"{let mut r=BufReader::new(std::fs::File::open(model_dir.join("predictions.csv")).map_err(|e|e.to_string())?).lines();if r.next().ok_or("replay header")?.map_err(|e|e.to_string())?!="station,family,track,origin,lead,target_c,prediction_c"{return Err("replay header".into())}Some(r)}else{None};
 let mut w=BufWriter::new(std::fs::File::create(&out).map_err(|e|e.to_string())?);
 writeln!(w,"station,family,track,origin,lead,target_c,prediction_c").map_err(|e|e.to_string())?;
 let(mut abs,mut sq,mut bias,mut maxdiff)=(0.,0.,0.,0f64);
 for r in &rows{let o=r.input.origin;let g=grid.get(&o).ok_or("missing grid")?;let mut x=r.input.x.to_vec();x.extend(grid_scales.iter().enumerate().map(|(i,(m,s))|(g[i]-m)/s));let mut t=Vec::new();if family=="encoder"{let k=c025_tiles::lag_indices(o,t0,tiles.len())?;for j in 0..600{let(m,s)=tile_scales[j/25];t.push((tiles[k[j/150]][j%150]as f64-m)/s);}}
 if x.iter().chain(t.iter()).any(|v|!v.is_finite()){return Err("nonfinite input".into())}
 let p=predict(&r.input,&x,&t);if p.len()!=24{return Err("prediction shape".into())}
 for j in 0..24{let v=p[j];let y=r.target[j];let e=v-y;if !e.is_finite(){return Err("prediction finite".into())}
 if let Some(old)=replay.as_mut(){let l=old.next().ok_or("short replay")?.map_err(|e|e.to_string())?;let z:Vec<_>=l.split(',').collect();if z.len()!=7||z[0]!=site||z[1]!=family||z[2]!=track||z[3]!=o.to_string()||z[4]!=(j+1).to_string()||number(z[5])?!=y{return Err("replay identity/target".into())}let diff=(number(z[6])?-v).abs();if diff>1e-9{return Err(format!("replay parity {site}/{family}/{track} {o} {} {diff}",j+1))}maxdiff=maxdiff.max(diff);}
 abs+=e.abs();sq+=e*e;bias+=e;writeln!(w,"{site},{family},{track},{o},{},{y:.17},{v:.17}",j+1).map_err(|e|e.to_string())?;}}
 if replay.as_mut().is_some_and(|r|r.next().is_some()){return Err("extra replay rows".into())}
 w.flush().map_err(|e|e.to_string())?;let count=(n*24)as f64;
 println!("inference,{site},{family},{track},{year},{n},{params},{:.12},{:.12},{:.12},{maxdiff:.17}",abs/count,(sq/count).sqrt(),bias/count);
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
