//! C026 assessment-only correction inference. No fitting API called.
use aevral::{c026_residual::{self,Row},weather};
use std::{collections::BTreeMap,io::{BufRead,BufReader,BufWriter,Write}};
type Key=(String,String,String);
fn lines(path:&str)->Result<impl Iterator<Item=Result<String,std::io::Error>>,String>{Ok(BufReader::new(std::fs::File::open(path).map_err(|e|e.to_string())?).lines())}
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=5{return Err("usage: c026_assess_residual site parameters.csv input.csv predictions.csv".into())}
 let site=&a[1];
 let expected=match site.as_str(){"KSEA"=>[648,156360,52162],"KORD"=>[648,153480,51202],_=>return Err("site".into())};
 let recipes=[("raw","HRRR",0),("raw","GFS",0),("raw","mean",0),("dense-hourly","LAV",1),("dense-native","LAV",2),("dense-native","NBS",2),("dense-native","mean",2)];
 let mut params:BTreeMap<Key,BTreeMap<usize,f64>>=BTreeMap::new();
 let mut pl=lines(&a[2])?;
 if pl.next().transpose().map_err(|e|e.to_string())?.as_deref()!=Some("station,track,model,algorithm,index,coefficient,train_support"){return Err("parameter header".into())}
 for l in pl{let l=l.map_err(|e|e.to_string())?;let v:Vec<_>=l.split(',').collect();
  if v.len()!=7||v[0]!=site||!recipes.iter().any(|&(t,m,_)|v[1]==t&&v[2]==m)||!["bias","ridge"].contains(&v[3]){return Err("parameter identity".into())}
  let j=v[4].parse::<usize>().map_err(|e|e.to_string())?;let x=v[5].parse::<f64>().map_err(|e|e.to_string())?;
  if j>=if v[3]=="bias"{24}else{9}||!x.is_finite(){return Err("parameter shape".into())}
  if params.entry((v[1].into(),v[2].into(),v[3].into())).or_default().insert(j,x).is_some(){return Err("duplicate coefficient".into())}
 }
 if params.len()!=14{return Err("parameter recipe count".into())}
 let mut frozen=BTreeMap::new();
 for &(t,m,_) in &recipes{
  let b=params.remove(&(t.into(),m.into(),"bias".into())).ok_or("missing bias")?;
  let w=params.remove(&(t.into(),m.into(),"ridge".into())).ok_or("missing ridge")?;
  if b.len()!=24||w.len()!=9{return Err("parameter length".into())}
  frozen.insert((t,m),(std::array::from_fn::<_,24,_>(|j|b[&j]),std::array::from_fn::<_,9,_>(|j|w[&j])));
 }
 let mut il=lines(&a[3])?;
 if il.next().transpose().map_err(|e|e.to_string())?.as_deref()!=Some("track,model,partition,origin,horizon,forecast_c,last_c,target_c"){return Err("input header".into())}
 let mut out=BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(&a[4]).map_err(|e|e.to_string())?);
 writeln!(out,"station,track,model,origin,horizon,target_c,forecast_c,bias_c,ridge_c").map_err(|e|e.to_string())?;
 let lo=weather::minute("2026-01-01 00:00")?;let hi=weather::minute("2026-11-01 00:00")?;
 let mut prev=BTreeMap::new();let mut counts=BTreeMap::new();
 for l in il{let l=l.map_err(|e|e.to_string())?;let v:Vec<_>=l.split(',').collect();
  if v.len()!=8||v[2]!="assessment"{return Err("not assessment".into())}
  let &(t,m,_)=recipes.iter().find(|&&(t,m,_)|t==v[0]&&m==v[1]).ok_or("unknown recipe")?;
  let o=v[3].parse::<i64>().map_err(|e|e.to_string())?;let h=v[4].parse::<usize>().map_err(|e|e.to_string())?;
  let p=v[5].parse::<f64>().map_err(|e|e.to_string())?;let last=v[6].parse::<f64>().map_err(|e|e.to_string())?;let y=v[7].parse::<f64>().map_err(|e|e.to_string())?;
  if o%60!=0||o+60<lo||o+1440>=hi||!(1..=24).contains(&h)||[p,last,y].iter().any(|v|!v.is_finite()){return Err("invalid assessment row".into())}
  if prev.insert((t,m),(o,h)).is_some_and(|k|k>=(o,h)){return Err("duplicate or unordered key".into())}
  *counts.entry((t,m)).or_insert(0usize)+=1;
  let r=Row{origin:o,horizon:h,forecast:p,last,target:y};let(b,w)=&frozen[&(t,m)];
  let q=c026_residual::predict_bias(b,r);let z=c026_residual::predict_ridge(w,r);
  if !q.is_finite()||!z.is_finite(){return Err("nonfinite correction".into())}
  writeln!(out,"{site},{t},{m},{o},{h},{y:.17e},{p:.17e},{q:.17e},{z:.17e}").map_err(|e|e.to_string())?;
 }
 for &(t,m,i) in &recipes{if counts.get(&(t,m))!=Some(&expected[i]){return Err(format!("coverage {t}/{m}"))}}
 out.flush().map_err(|e|e.to_string())?;println!("PASS {site} 14 frozen models; zero fits");Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
