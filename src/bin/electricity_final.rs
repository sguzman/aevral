//! C021 frozen finalist refit and locked test, with artifact reload parity.
use aevral::{electricity::{Grid,Split,Stats},electricity_fit::{self,Learned,Scale}};
use std::{fs::{self,File},io::{BufReader,BufWriter,Write},path::Path,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a=std::env::args().collect::<Vec<_>>();
 if a.len()!=6{return Err("usage: electricity_final RECIPE GRID ORIGINS OUTPUT FINALISTS_LOCK".into())}
 let lock=fs::read_to_string(&a[5])?;
 if lock!="L02\nL01\nT03\n"||!lock.lines().any(|id|id==a[1]){return Err("not a frozen finalist".into())}
 if Path::new(&a[4]).join("predictions.csv").exists(){return Err("refusing to overwrite locked test predictions".into())}
 let r=electricity_fit::recipe(&a[1])?;
 let grid=Grid::read(BufReader::new(File::open(&a[2])?))?;
 let origins=grid.verify_origins(BufReader::new(File::open(&a[3])?))?;
 let scale=Scale::fit(&grid,electricity_fit::cutoff(true))?;
 let rows=electricity_fit::training_rows(&grid,&origins,r,scale,true);
 assert_eq!(rows.len(),68291);
 let out=Path::new(&a[4]);fs::create_dir_all(out)?;
 let start=Instant::now();
 let is_tree=r.id.starts_with('T');
 let mut tree_predictions=None;
 let mut tree_counts=None;
 let m=if is_tree{
  let x=origins.iter().filter(|(_,s)|*s==Split::Test).map(|&(i,_)|scale.x(&grid,i,r)).collect::<Vec<_>>();
  let result=aevral::electricity_boosting::fit(r,&rows,&x,out,start)?;
  let copy=aevral::electricity_boosting::predict_catboost(&x,&out.join("models"),&out.join("reload-scratch"),Instant::now())?;
  if copy!=result.predictions{return Err("saved CatBoost reload parity mismatch".into())}
  tree_counts=Some((result.trees,result.leaves,result.bytes));tree_predictions=Some(copy);None
 }else{Some(Learned::fit(r,&rows,start)?)};
 let fit_seconds=start.elapsed().as_secs_f64();
 let params=m.as_ref().map(Learned::parameters).unwrap_or(0);
 let artifact=match m.as_ref(){Some(m)=>m.artifact()?,None=>None};
 let loaded=if let Some(ref b)=artifact{fs::write(out.join("model.bin"),b)?;Some(Learned::reload(r,&fs::read(out.join("model.bin"))?)?)}else{None};
 if let Some((trees,leaves,bytes))=tree_counts{println!("tree-summary,{},{trees},{leaves},{bytes}",r.id);}
 fs::write(out.join("scale.csv"),format!("n,mean,sd\n{},{:.17},{:.17}\n",scale.n,scale.mean,scale.sd))?;
 fs::write(out.join("fit.csv"),format!("recipe,width,residual,epochs,seed,train_origins,parameters,fit_seconds,serialized\n{},{},{},{},42,{},{},{:.6},{}\n",r.id,r.width,r.residual,r.epochs,rows.len(),params,fit_seconds,artifact.is_some()||is_tree))?;
 drop(rows);
 if !is_tree&&loaded.is_none(){return Err("missing finalist artifact".into())}
 let mut pred=BufWriter::new(File::create(out.join("predictions.csv"))?);
 writeln!(pred,"origin_minute,lead,target_mw,prediction_mw")?;
 let mut scores=[Stats::default();25];let mut peak=Stats::default();let mut count=0;
 for(i,s)in origins{if s!=Split::Test{continue}
  let x=scale.x(&grid,i,r);let p=if let Some(ref tree)=tree_predictions{tree[count]}else{m.as_ref().unwrap().predict(&x)};
  if let Some(ref copy)=loaded{if p!=copy.predict(&x){return Err("model reload parity mismatch".into())}}
  let p=scale.invert(p,grid.daily(i),r);let y=grid.target(i);
  for j in 0..24{
   if !p[j].is_finite(){return Err("nonfinite model prediction".into())}
   scores[0].add(y[j],p[j]);scores[j+1].add(y[j],p[j]);
   writeln!(pred,"{},{},{},{:.17}",grid.start+i as i64*60,j+1,y[j],p[j])?;
  }
  peak.add(y.into_iter().fold(f64::NEG_INFINITY,f64::max),p.into_iter().fold(f64::NEG_INFINITY,f64::max));count+=1;
 }
 assert_eq!(count,17280);assert_eq!(scores[0].n,414720);pred.flush()?;
 let mut f=BufWriter::new(File::create(out.join("metrics.csv"))?);
 writeln!(f,"recipe,lead,n,mae_mw,rmse_mw,wape_pct,bias_mw")?;
 for(h,s)in scores.iter().enumerate(){let v=s.metrics();let line=format!("{},{h},{},{:.9},{:.9},{:.9},{:.9}",r.id,s.n,v[0],v[1],v[2],v[3]);writeln!(f,"{line}")?;if h==0{println!("result,{line}");}}
 let v=peak.metrics();fs::write(out.join("peak.csv"),format!("recipe,origins,mae_mw,rmse_mw,wape_pct,bias_mw\n{},{},{:.9},{:.9},{:.9},{:.9}\n",r.id,peak.n,v[0],v[1],v[2],v[3]))?;
 fs::write(out.join("reload.txt"),format!("{},pass,17280,414720\n",r.id))?;
 println!("fit,{},seconds,{fit_seconds:.6},parameters,{params}",r.id);
 Ok(())
}
