//! P06 historical transfer runner. Prefit mode freezes source/cohort identities without fitting.
use aevral::{c024_features::{Track,HistoryScales,PooledHistoryScales},c024_model::{self,CORE_SITES,Input,TrainRow,TargetScale,FitConfig,ModelAdapter,DenseControl},c024_moderntcn::{ModernTcnAdapter,Recipe as Mc},c024_transformer_model::TransformerAdapter,c024_tokens::Recipe as Pt,features::tournament::{self,deploy,station::{StationBins,ConflictPolicy},EvaluationRow},weather::{self,Station}};
use std::{path::{Path,PathBuf},io::{Write,BufWriter},fs::{self,File},time::{Duration,Instant}};
const ALL:[&str;10]=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL","NZAA","WSSS"];
struct Site{ id:String,data:StationBins,selected:Vec<(i64,[f64;24])>,local:Option<HistoryScales>,scale:Option<TargetScale>,eval:Vec<EvaluationRow>}
fn load(id:&str,root:&Path,year:&str,local:bool,log:&mut impl Write)->Result<Site,String>{
 let(provider,policy)=match id{"KSEA"=>("SEA",ConflictPolicy::LegacyExposed),"KLAX"=>("LAX",ConflictPolicy::LaxLive2026),"KDEN"=>("DEN",ConflictPolicy::GlobalPilot),"KLGA"=>("LGA",ConflictPolicy::GlobalPilot),"KMIA"=>("MIA",ConflictPolicy::GlobalPilot),"KORD"=>("ORD",ConflictPolicy::GlobalPilot),"KPHX"=>("PHX",ConflictPolicy::GlobalPilot),"PHNL"|"NZAA"|"WSSS"=>(id,ConflictPolicy::GlobalPilot),_=>return Err("unknown station".into())};
 let paths:Vec<_>=fs::read_to_string(root.join(format!("{id}.paths"))).map_err(|e|e.to_string())?.lines().map(PathBuf::from).collect();
 if paths.len()!=12{return Err("expected twelve source files".into())}
 let fold=tournament::Fold::retrospective(year)?;let cutoff=fold.start;let first=weather::minute("2015-01-01 00:00")?+60;
 let(data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,first,fold.end-60,policy)?;
 let io=|e:std::io::Error|e.to_string();
 for h in hashes{writeln!(log,"source,{id},{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>()).map_err(io)?;}
 let core=CORE_SITES.contains(&id);
 // For held-out global evaluation, use identity A scaling solely to enumerate eligible origins.
 // No held-out training rows or statistics are constructed.
 let (selected,history,scale,a,train_count)=if core||local{
  let(train,a)=tournament::prepare_training(&data.bins,first,cutoff)?;
  if train.len()<40000{return Err("training coverage gate".into())}
  let n=if local{8192}else{1024};
  let selected:Vec<_>=(0..n).map(|i|{let r=&train[i*(train.len()-1)/(n-1)];(r.input.origin,r.target)}).collect();
  let h=if local{Some(HistoryScales::fit(&data,&data.station,Track::C,cutoff,&selected.iter().map(|r|r.0).collect::<Vec<_>>())?)}else{None};
  let v=a.values();let s=if local{Some(TargetScale::new(v[0],v[1])?)}else{None};
  (selected,h,s,a,train.len())
 }else{(Vec::new(),None,None,tournament::OriginScales::from_values([0.,1.,0.,1.,0.,1.,0.,1.,0.,1.])?,0)};
 let eval=deploy::evaluation(&data,cutoff,fold.end,a)?;
 let coverage=deploy::coverage(&data,cutoff,fold.end)?;
 let expected=include_str!("../../results/C024/coverage/folds.csv").lines().skip(1).find_map(|l|{let c:Vec<_>=l.split(',').collect();(c[0]==id&&c[1]==year).then(||c[7].parse::<usize>())}).ok_or("missing coverage lock")?.map_err(|_|"invalid coverage lock")?;
 if eval.len()!=expected||eval.len()*100<70*coverage.possible{return Err("evaluation coverage mismatch".into())}
 for month in [1,4,7,10]{let start=weather::minute(&format!("{year}-{month:02}-01 00:00"))?;let end=if month==10{fold.end}else{weather::minute(&format!("{year}-{:02}-01 00:00",month+3))?};let possible=(end-start)/60;let n=eval.iter().filter(|r|r.input.origin+60>=start&&r.input.origin+60<end).count();if n*2<possible as usize{return Err("quarter coverage gate".into())}}
 writeln!(log,"cohort,{id},{train_count},{},{}",selected.len(),eval.len()).map_err(io)?;
 for(o,_)in &selected{writeln!(log,"selected,{id},{o}").map_err(io)?;}
 for r in &eval{writeln!(log,"eval_origin,{id},{}",r.input.origin).map_err(io)?;}
 Ok(Site{id:id.into(),data,selected,local:history,scale,eval})
}
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=8{return Err("usage: c024_transfer preflight|fit YEAR RECIPE pooled|NZAA|WSSS source-root output-dir frozen-log".into())}
 let(mode,year,recipe,scope)=(&a[1],&a[2],&a[3],&a[4]);
 if !["preflight","fit"].contains(&mode.as_str())||!["2024","2025"].contains(&year.as_str())||!["MC-C","PT-C","dense-C"].contains(&recipe.as_str())||!["pooled","NZAA","WSSS"].contains(&scope.as_str()){return Err("unlocked run".into())}
 let pooled=scope=="pooled";let ids:Vec<&str>=if pooled{ALL.to_vec()}else{vec![scope.as_str()]};
 let fold=tournament::Fold::retrospective(year)?;let cutoff=fold.start;let out=Path::new(&a[6]);let io=|e:std::io::Error|e.to_string();fs::create_dir_all(out).map_err(io)?;
 let mut log=Vec::new();writeln!(log,"fold,{year},{cutoff},{}",fold.end).map_err(io)?;
 let sites=ids.iter().map(|id|load(id,Path::new(&a[5]),year,!pooled,&mut log)).collect::<Result<Vec<_>,_>>()?;
 let origin_lists:Vec<Vec<i64>>=sites.iter().take(8).map(|s|s.selected.iter().map(|r|r.0).collect()).collect();
 let shared=if pooled{let refs:Vec<_>=sites.iter().take(8).zip(&origin_lists).map(|(s,o)|(s.id.as_str(),&s.data,o.as_slice())).collect();Some(PooledHistoryScales::fit(cutoff,&refs)?)}else{None};
 let scale=if pooled{let refs:Vec<_>=sites.iter().take(8).map(|s|(s.id.as_str(),s.selected.as_slice())).collect();c024_model::pooled_target_scale(cutoff,&refs)?}else{sites[0].scale.ok_or("missing local target scale")?};
 writeln!(log,"target_scale,{:?}",scale.values()).map_err(io)?;
 let moments=if let Some(s)=&shared{&s.moments}else{&sites[0].local.as_ref().ok_or("missing local scale")?.moments};
 for(j,m)in moments.iter().enumerate(){writeln!(log,"history_scale,{j},{},{:.17},{:.17}",m.n,m.mean,m.sd()).map_err(io)?;}
 fs::write(out.join("cohort.log"),&log).map_err(io)?;
 if mode=="preflight"{return Ok(())}
 if fs::read(&a[7]).map_err(io)?!=log{return Err("prefit cohort/source/scale lock mismatch".into())}
 let encode=|s:&Site,o:i64|->Result<Input,String>{Ok(Input{origin:o,values:if let Some(h)=&shared{h.encode(&s.data,o)?}else{s.local.as_ref().ok_or("missing local history")?.encode(&s.data,o)?}})};
 let mut rows=Vec::new();let mut labels=Vec::new();
 for s in &sites{for(o,y)in &s.selected{rows.push(TrainRow{input:encode(s,*o)?,target:scale.normalize(*y)?});labels.push(s.id.as_str());}}
 if rows.len()!=8192{return Err("training sample count mismatch".into())}
 let cfg=FitConfig{seed:42,epochs:12,time_limit:Duration::from_secs(1500)};
 let now=Instant::now();
 let fit:Box<dyn ModelAdapter>=match(recipe.as_str(),pooled){
 ("MC-C",true)=>Box::new(ModernTcnAdapter::fit_pooled(Mc::McC,cutoff,scale,&rows,cfg,&labels)?),
 ("MC-C",false)=>Box::new(ModernTcnAdapter::fit(Mc::McC,cutoff,scale,&rows,cfg)?),
 ("PT-C",true)=>Box::new(TransformerAdapter::fit_pooled(Pt::PtC,cutoff,scale,&rows,cfg,&labels)?),
 ("PT-C",false)=>Box::new(TransformerAdapter::fit(Pt::PtC,cutoff,scale,&rows,cfg)?),
 ("dense-C",true)=>Box::new(DenseControl::fit_pooled(Track::C,cutoff,scale,&rows,&labels,cfg)?),
 ("dense-C",false)=>Box::new(DenseControl::fit(Track::C,cutoff,scale,&rows,cfg)?),_=>return Err("invalid recipe".into())};
 let bytes=fit.save()?;let restored:Box<dyn ModelAdapter>=match recipe.as_str(){"MC-C"=>Box::new(ModernTcnAdapter::load(&bytes,Mc::McC,cutoff,scale)?),"PT-C"=>Box::new(TransformerAdapter::load(&bytes,Pt::PtC,cutoff,scale)?),_=>Box::new(DenseControl::load(&bytes,Track::C,cutoff,scale)?)};
 if restored.save()?!=bytes{return Err("model reload mismatch".into())}
 let sample=encode(&sites[0],sites[0].eval[0].input.origin)?;if fit.predict(&sample)?.point!=restored.predict(&sample)?.point{return Err("prediction reload mismatch".into())}
 fs::write(out.join("model.bin"),bytes).map_err(io)?;fs::write(out.join("fit.txt"),format!("recipe={recipe}\nscope={scope}\nyear={year}\nparameters={}\nfit_seconds={:.9}\n",fit.parameters(),now.elapsed().as_secs_f64())).map_err(io)?;
 for s in &sites{let mut w=BufWriter::new(File::create(out.join(format!("{}-predictions.csv",s.id))).map_err(io)?);writeln!(w,"origin,lead,target_c,prediction_c").map_err(io)?;for r in &s.eval{if now.elapsed().as_secs()>1700{return Err("runtime guard".into())}let p=restored.predict(&encode(s,r.input.origin)?)?.point;for h in 0..24{writeln!(w,"{},{},{},{}",r.input.origin,h+1,r.target[h],p[h]).map_err(io)?;}}w.flush().map_err(io)?;}
 Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
