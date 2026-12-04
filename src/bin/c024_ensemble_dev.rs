//! No-fit development-only ensemble and diversity diagnostics.
use aevral::c024_score::{self,Row};
use std::{fs::File,io::BufReader,path::Path};
const MEMBERS:[&str;10]=["incumbent","E08-L","E08-R","E08-M","MC-C","PT-C","MB-C","SD-C","MM-C","TM-B"];
fn center(p:&[f64;10])->f64{p[..4].iter().sum::<f64>()/4.}
fn fifth(p:&[f64;10],k:usize)->f64{(p[..4].iter().sum::<f64>()+p[k])/5.}
fn omit(p:&[f64;10],k:usize)->f64{p.iter().enumerate().filter(|(j,_)|*j!=k).map(|(_,x)|*x).sum::<f64>()/9.}
#[derive(Default,Clone,Copy)]struct Cov{n:usize,x:f64,y:f64,xx:f64,yy:f64,xy:f64}
impl Cov{
 fn add(&mut self,x:f64,y:f64){self.n+=1;let dx=x-self.x;let dy=y-self.y;self.x+=dx/self.n as f64;self.y+=dy/self.n as f64;self.xx+=dx*(x-self.x);self.yy+=dy*(y-self.y);self.xy+=dx*(y-self.y);}
 fn corr(self)->Option<f64>{if self.xx<=0.||self.yy<=0.{None}else{Some(self.xy/(self.xx*self.yy).sqrt())}}
}
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn run(root:&Path,station:&str,year:&str)->Result<(),String>{
 if !["2023","2024"].contains(&year){return Err("development years only".into())}
 if !["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"].contains(&station){return Err("unknown site".into())}
 let all=MEMBERS.iter().map(|m|read(&root.join(format!("c024-oof-{year}-{station}-{m}/output/predictions.csv")))).collect::<Result<Vec<_>,_>>()?;
 for r in &all[1..]{c024_score::paired(&all[0],r)?;}
 let mut cov=[[Cov::default();10];10];
 let mut forecasts:Vec<Vec<Row>>=(0..18).map(|_|Vec::with_capacity(all[0].len())).collect();
 for i in 0..all[0].len(){
  let r=&all[0][i];let p=std::array::from_fn(|k|all[k][i].prediction);
  let e=p.map(|v|v-r.target);
  for a in 0..10{for b in a..10{cov[a][b].add(e[a],e[b]);}}
  let mut v=[0.;18];v[0]=center(&p);for k in 4..10{v[k-3]=fifth(&p,k);}
  v[7]=p.iter().sum::<f64>()/10.;for k in 0..10{v[8+k]=omit(&p,k);}
  for(k,prediction)in v.into_iter().enumerate(){forecasts[k].push(Row{origin:r.origin,lead:r.lead,target:r.target,prediction});}
 }
 let base=c024_score::score(&forecasts[0])?;
 for(k,rows)in forecasts.iter().enumerate(){
  let name=match k{0=>"E08".to_string(),1..=6=>format!("E08+{}",MEMBERS[k+3]),7=>"all-ten-diagnostic".into(),_=>format!("omit-{}",MEMBERS[k-8])};
  let (m,_)=c024_score::paired(rows,&forecasts[0])?;
  for h in 0..25{println!("metric,{station},{year},{name},{h},{},{:.12},{:.12},{:.12},{:.12}",m[h].n,m[h].mae(),m[h].rmse(),m[h].bias(),m[h].mae()/base[h].mae());}
 }
 for a in 0..10{for b in a..10{let c=cov[a][b];let corr=c.corr().map(|v|format!("{v:.12}")).unwrap_or_else(||"undefined".into());println!("correlation,{station},{year},{},{},{},{corr}",MEMBERS[a],MEMBERS[b],c.n);}}
 Ok(())
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();if a.len()!=4{return Err("usage: c024_ensemble_dev extracted-root station year".into())}run(Path::new(&a[1]),&a[2],&a[3])}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn exact_means(){let p=[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.];assert_eq!(center(&p),2.5);assert_eq!(fifth(&p,4),3.);assert_eq!(fifth(&p,9),4.);assert_eq!(omit(&p,9),5.);}
 #[test]fn covariance(){let mut c=Cov::default();for i in 1..10{c.add(i as f64, -2.*i as f64+5.);}assert!((c.corr().unwrap()+1.).abs()<1e-12);let mut c=Cov::default();c.add(1.,2.);c.add(1.,3.);assert!(c.corr().is_none());}
}
