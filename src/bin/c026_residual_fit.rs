//! Fit each predeclared C026 correction once, using train rows only.
use aevral::{c026_residual::{self,Row},weather};
use std::{collections::BTreeMap,io::{BufRead,BufReader,BufWriter,Write},path::Path};
#[derive(Default)]struct Group{train:Vec<Row>,dev:Vec<Row>}
#[derive(Default)]struct Metric{n:usize,abs:f64,sq:f64,bias:f64}
impl Metric{fn add(&mut self,p:f64,y:f64){let e=p-y;self.n+=1;self.abs+=e.abs();self.sq+=e*e;self.bias+=e;}}
fn run()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=4{return Err("usage: c026_residual_fit site input.csv output_dir".into())}
 let site=&a[1];let sizes=match site.as_str(){"KSEA"=>[(2832,768),(239808,191664),(181109,63972)],"KORD"=>[(3000,768),(254280,184800),(192249,61684)],_=>return Err("site".into())};
 let recipes=[("raw","HRRR",0),("raw","GFS",0),("raw","mean",0),("dense-hourly","LAV",1),("dense-native","LAV",2),("dense-native","NBS",2),("dense-native","mean",2)];
 let mut groups:BTreeMap<(&str,&str),Group>=recipes.iter().map(|&(t,m,_)|((t,m),Group::default())).collect();
 let start=weather::minute("2021-05-01 00:00")?;let cutoff=weather::minute("2025-01-01 00:00")?;let end=weather::minute("2026-01-01 00:00")?;
 let mut lines=BufReader::new(std::fs::File::open(&a[2]).map_err(|e|e.to_string())?).lines();
 if lines.next().transpose().map_err(|e|e.to_string())?.as_deref()!=Some("track,model,partition,origin,horizon,forecast_c,last_c,target_c"){return Err("input header".into())}
 for line in lines{
  let line=line.map_err(|e|e.to_string())?;let v:Vec<_>=line.split(',').collect();
  if v.len()!=8{return Err("input shape".into())}
  let o=v[3].parse::<i64>().map_err(|e|e.to_string())?;let h=v[4].parse::<usize>().map_err(|e|e.to_string())?;
  let p=v[5].parse::<f64>().map_err(|e|e.to_string())?;let last=v[6].parse::<f64>().map_err(|e|e.to_string())?;let y=v[7].parse::<f64>().map_err(|e|e.to_string())?;
  let (lo,hi)=match v[2]{"train"=>(start,cutoff),"dev"=>(cutoff,end),_=>return Err("assessment or invalid partition".into())};
  if o+60<lo||o+1440>=hi||o%60!=0||!(1..=24).contains(&h)||[p,last,y].iter().any(|x|!x.is_finite()){return Err("invalid row".into())}
  let &(track,model,_)=recipes.iter().find(|&&(t,m,_)|t==v[0]&&m==v[1]).ok_or("unknown recipe")?;
  let g=groups.get_mut(&(track,model)).ok_or("missing recipe group")?;
  let rows=if v[2]=="train"{&mut g.train}else{&mut g.dev};
  if rows.last().is_some_and(|r|(r.origin,r.horizon)>=(o,h)){return Err("duplicate or unordered target".into())}
  rows.push(Row{origin:o,horizon:h,forecast:p,last,target:y});
 }
 for &(t,m,i) in &recipes{let g=&groups[&(t,m)];if (g.train.len(),g.dev.len())!=sizes[i]{return Err(format!("wrong coverage {t}/{m} {}/{}",g.train.len(),g.dev.len()))}}
 let out=Path::new(&a[3]);std::fs::create_dir_all(out).map_err(|e|e.to_string())?;
 let create=|name:&str|std::fs::OpenOptions::new().write(true).create_new(true).open(out.join(name)).map(BufWriter::new).map_err(|e|e.to_string());
 let mut journal=create("fit-journal.csv")?;let mut params=create("parameters.csv")?;let mut pred=create("predictions.csv")?;let mut metrics=create("metrics.csv")?;
 writeln!(journal,"station,track,model,algorithm,status,train_targets").map_err(|e|e.to_string())?;
 writeln!(params,"station,track,model,algorithm,index,coefficient,train_support").map_err(|e|e.to_string())?;
 writeln!(pred,"station,track,model,origin,horizon,target_c,forecast_c,bias_c,ridge_c").map_err(|e|e.to_string())?;
 writeln!(metrics,"station,track,model,algorithm,targets,mae,rmse,bias").map_err(|e|e.to_string())?;
 let mut fits=0;
 for &(t,m,_) in &recipes{
  let g=&groups[&(t,m)];let n=g.train.len();
  writeln!(journal,"{site},{t},{m},bias,start,{n}").map_err(|e|e.to_string())?;journal.flush().map_err(|e|e.to_string())?;
  let (b,c)=c026_residual::bias(&g.train)?;
  for j in 0..24{writeln!(params,"{site},{t},{m},bias,{j},{:.17e},{}",b[j],c[j]).map_err(|e|e.to_string())?;}params.flush().map_err(|e|e.to_string())?;
  writeln!(journal,"{site},{t},{m},bias,success,{n}").map_err(|e|e.to_string())?;journal.flush().map_err(|e|e.to_string())?;fits+=1;
  writeln!(journal,"{site},{t},{m},ridge,start,{n}").map_err(|e|e.to_string())?;journal.flush().map_err(|e|e.to_string())?;
  let w=c026_residual::ridge(&g.train)?;
  for j in 0..9{writeln!(params,"{site},{t},{m},ridge,{j},{:.17e},{n}",w[j]).map_err(|e|e.to_string())?;}params.flush().map_err(|e|e.to_string())?;
  writeln!(journal,"{site},{t},{m},ridge,success,{n}").map_err(|e|e.to_string())?;journal.flush().map_err(|e|e.to_string())?;fits+=1;
  let mut a=[Metric::default(),Metric::default(),Metric::default()];
  for &r in &g.dev{
   let q=c026_residual::predict_bias(&b,r);let z=c026_residual::predict_ridge(&w,r);
   if !q.is_finite()||!z.is_finite(){return Err("nonfinite prediction".into())}
   for (s,p) in a.iter_mut().zip([r.forecast,q,z]){s.add(p,r.target)}
   writeln!(pred,"{site},{t},{m},{},{},{:.17e},{:.17e},{q:.17e},{z:.17e}",r.origin,r.horizon,r.target,r.forecast).map_err(|e|e.to_string())?;
  }
  for (alg,s) in ["direct","bias","ridge"].iter().zip(&a){let n=s.n as f64;writeln!(metrics,"{site},{t},{m},{alg},{},{:.12},{:.12},{:.12}",s.n,s.abs/n,(s.sq/n).sqrt(),s.bias/n).map_err(|e|e.to_string())?;}
 }
 if fits!=14{return Err("fit count".into())}
 pred.flush().map_err(|e|e.to_string())?;metrics.flush().map_err(|e|e.to_string())?;
 println!("PASS {site} {fits}");Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}
