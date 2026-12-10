//! C036 M02-A: direct quarterly SPF controls and fixed D1 headline hybrids.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform,RidgeSystem};
use std::{env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::PathBuf};
#[derive(Clone)]struct Row{series:String,quarter:String,h:usize,target:String,release:String,available:String,part:String,fold:String,spf:f64,persist:f64,y:f64}
fn main(){
 let args=env::args_os().collect::<Vec<_>>();assert_eq!(args.len(),3);
 let out=PathBuf::from(&args[2]);fs::create_dir_all(&out).unwrap();
 let mut lines=BufReader::new(File::open(&args[1]).unwrap()).lines().map(Result::unwrap);
 assert_eq!(lines.next().unwrap(),"series,survey_quarter,horizon,target_quarter,release_date,target_available,partition,fold,spf,last_quarter,last_available,persistence,actual");
 let rows=lines.map(|l|{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),13);assert!(r[10]<r[4]&&r[4]<r[5]&&r[5]<="2021-01-01");let q=Row{series:r[0].into(),quarter:r[1].into(),h:r[2].parse().unwrap(),target:r[3].into(),release:r[4].into(),available:r[5].into(),part:r[6].into(),fold:r[7].into(),spf:r[8].parse().unwrap(),persist:r[11].parse().unwrap(),y:r[12].parse().unwrap()};assert!([q.spf,q.persist,q.y].iter().all(|v|v.is_finite()));q}).collect::<Vec<_>>();
 let mut pred=BufWriter::new(File::create(out.join("predictions.csv")).unwrap());let mut fits=BufWriter::new(File::create(out.join("fits.csv")).unwrap());let mut params=BufWriter::new(File::create(out.join("parameters.csv")).unwrap());
 writeln!(pred,"series,horizon,fold,survey_quarter,target_quarter,release_date,recipe,prediction_pp,actual_pp").unwrap();
 writeln!(fits,"series,horizon,fold,recipe,n_train,n_dev,intercept,kkt_residual").unwrap();
 writeln!(params,"series,horizon,fold,recipe,feature,mean,scale,weight").unwrap();
 let emit=|w:&mut BufWriter<File>,r:&Row,recipe:&str,p:f64|{assert!(p.is_finite());writeln!(w,"{},{},{},{},{},{},{recipe},{p:.17e},{:.17e}",r.series,r.h,r.fold,r.quarter,r.target,r.release,r.y).unwrap();};
 let mut direct=0;let mut trained=0;let mut count=0;
 for r in rows.iter().filter(|r|r.part=="development"){for (name,p) in [("spf",r.spf),("persistence",r.persist),("blend_half",(r.spf+r.persist)/2.)]{emit(&mut pred,r,name,p);direct+=1;}}
 for h in 0..5{
 let tr=rows.iter().filter(|r|r.series=="CPI"&&r.h==h&&r.release.as_str()<"2012-01-01"&&r.available.as_str()<"2012-01-01"&&r.part!="gap").collect::<Vec<_>>();
 let dv=rows.iter().filter(|r|r.series=="CPI"&&r.h==h&&r.fold=="D1").collect::<Vec<_>>();assert_eq!(tr.len(),47-h);assert_eq!(dv.len(),12);
 let residual=tr.iter().map(|r|r.y-r.spf).collect::<Vec<_>>();let avg=residual.iter().sum::<f64>()/tr.len() as f64;
 writeln!(fits,"CPI,{h},D1,spf_bias,{},12,{avg:.17e},0",tr.len()).unwrap();trained+=1;
 for r in &dv{emit(&mut pred,r,"spf_bias",r.spf+avg);count+=1;}
 let names=vec!["spf".to_string(),"persistence".to_string()];let x=tr.iter().map(|r|vec![Some(r.spf),Some(r.persist)]).collect::<Vec<_>>();let prep=prepare(&x,&names,&[0,1]).unwrap();assert_eq!(prep.columns.len(),2);
 for (name,y,is_residual) in [("ridge_direct",tr.iter().map(|r|r.y).collect::<Vec<_>>(),false),("ridge_residual",residual,true)]{
 let model=RidgeSystem::new(&prep.z,&y).unwrap().fit(0.1).unwrap();
 writeln!(fits,"CPI,{h},D1,{name},{},12,{:.17e},{:.17e}",tr.len(),model.intercept,model.residual).unwrap();
 for (c,v) in prep.columns.iter().zip(&model.weights){writeln!(params,"CPI,{h},D1,{name},{},{:.17e},{:.17e},{v:.17e}",c.name,c.mean,c.scale).unwrap();}
 for r in &dv{let z=transform(&[Some(r.spf),Some(r.persist)],&prep.columns);emit(&mut pred,r,name,model.predict(&z)+if is_residual{r.spf}else{0.});count+=1;}
 trained+=1;
 }
 }
 assert_eq!((direct,trained,count),(840,15,180));pred.flush().unwrap();fits.flush().unwrap();params.flush().unwrap();
 println!("PASS quarterly direct={direct} fitted_attempts={trained} fitted_predictions={count}; no assessment scores");
}
