//! Independent P05 scoring: verify locked origins, quantiles and matching baseline targets.
use aevral::c024_score::{self,Row};
use std::{fs::{self,File},io::{BufRead,BufReader},path::Path};
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
const Q:[f64;21]=[0.01,0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,0.99];
#[derive(Clone,Copy,Default)]
struct Prob{n:usize,pin:f64,c80:usize,c90:usize,w80:f64,w90:f64,cross:usize}
impl Prob{fn add(&mut self,y:f64,q:&[f64]){self.n+=1;for(i,&v)in q.iter().enumerate(){let e=y-v;self.pin+=if e>=0.{Q[i]*e}else{(Q[i]-1.)*e};}self.c80+=usize::from(q[2]<=y&&y<=q[18]);self.c90+=usize::from(q[1]<=y&&y<=q[19]);self.w80+=q[18]-q[2];self.w90+=q[19]-q[1];self.cross+=usize::from(q.windows(2).any(|x|x[0]>x[1]));}}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=8{return Err("usage: c024_chronos_audit station year history forecast.csv origins.csv baseline-root probability.csv".into())}
 let (station,year,h)=(&a[1],&a[2],&a[3]);if !["2025","2026"].contains(&year.as_str())||!["72","168"].contains(&h.as_str()){return Err("invalid cohort".into())}
 let prefix=format!("origin,{station},{year},{h},");
 let lock=fs::read_to_string(&a[5]).map_err(|e|e.to_string())?;
 let origins=lock.lines().map(|l|l.strip_prefix(&prefix).ok_or("bad origin prefix")?.parse::<i64>().map_err(|_|"bad origin")).collect::<Result<Vec<_>,_>>()?;
 let mut lines=BufReader::new(File::open(&a[4]).map_err(|e|e.to_string())?).lines();
 if lines.next().ok_or("no header")?.map_err(|e|e.to_string())?!="origin,lead,target_c,prediction_c,q01,q05,q10,q15,q20,q25,q30,q35,q40,q45,q50,q55,q60,q65,q70,q75,q80,q85,q90,q95,q99"{return Err("bad quantile header".into())}
 let mut rows=Vec::new();let mut p=[Prob::default();25];
 for l in lines{let l=l.map_err(|e|e.to_string())?;let c:Vec<_>=l.split(',').collect();if c.len()!=25{return Err("bad width".into())}
 let origin=c[0].parse::<i64>().map_err(|_|"bad origin")?;let lead=c[1].parse::<usize>().map_err(|_|"bad lead")?;
 let v=c[2..].iter().map(|x|x.parse::<f64>().map_err(|_|"bad numeric value")).collect::<Result<Vec<_>,_>>()?;
 if !(1..=24).contains(&lead)||v.iter().any(|v|!v.is_finite())||v[1]!=v[12]{return Err("invalid quantiles or median".into())}
 rows.push(Row{origin,lead,target:v[0],prediction:v[1]});p[0].add(v[0],&v[2..]);p[lead].add(v[0],&v[2..]);
 }
 let m=c024_score::score(&rows)?;
 if rows.chunks_exact(24).map(|r|r[0].origin).ne(origins.iter().copied()){return Err("origin lock mismatch".into())}
 let mut probs=String::from("station,year,history,lead,n,mean_pinball_21,coverage80,coverage90,mean_width80,mean_width90,crossing_rows\n");
 for(i,p)in p.iter().enumerate(){let n=p.n as f64;probs.push_str(&format!("{station},{year},{h},{i},{},{:.12},{:.12},{:.12},{:.12},{:.12},{}\n",p.n,p.pin/(21.*n),p.c80 as f64/n,p.c90 as f64/n,p.w80/n,p.w90/n,p.cross));}
 fs::write(&a[7],probs).map_err(|e|e.to_string())?;
 let root=Path::new(&a[6]);
 println!("station,year,history,baseline,lead,n,chronos_mae,baseline_mae,chronos_rmse,baseline_rmse,chronos_bias,baseline_bias,relative_mae");
 for name in ["persistence","E08","P13","E08-plus-MC-C","E08-plus-PT-C","E08-plus-MB-C","E08-plus-SD-C","E08-plus-MM-C","E08-plus-TM-B","stack-global","stack-lead","stack-spread-season","stack-city-shrinkage"]{
  let b=read(&root.join(format!("c024-assessment-{year}-42-{station}-{name}/output/predictions.csv")))?;
  let subset:Vec<_>=b.into_iter().filter(|r|origins.binary_search(&r.origin).is_ok()).collect();
  let (_,base)=c024_score::paired(&rows,&subset)?;
  for i in 0..25{let x=m[i];let y=base[i];let ratio=if y.mae()>0.{format!("{:.12}",x.mae()/y.mae())}else{String::new()};println!("{station},{year},{h},{name},{i},{},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{ratio}",x.n,x.mae(),y.mae(),x.rmse(),y.rmse(),x.bias(),y.bias());}
 }Ok(())
}
