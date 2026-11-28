//! Compare independently verified predictions on identical UTC origins.
use std::{collections::{BTreeMap,BTreeSet},fs::File,io::{BufRead,BufReader},path::Path};
const STATIONS:[&str;8]=["KSAN","PHNL","LPMA","WSSS","KPHX","SEQM","KORD","NZAA"];
fn lines(path:&Path)->impl Iterator<Item=String>{BufReader::new(File::open(path).unwrap()).lines().map(Result::unwrap)}
fn n(s:&str)->f64{let x=s.parse::<f64>().unwrap();assert!(x.is_finite());x}
#[derive(Default)]
struct Acc{n:usize,abs:f64,sq:f64,daily:f64,integer:usize,tenth:usize}
impl Acc{fn add(&mut self,y:f64,p:f64,d:f64){self.n+=1;self.abs+=(y-p).abs();self.sq+=(y-p).powi(2);self.daily+=(y-d).abs();self.integer+=usize::from((y-y.round()).abs()<1e-8);self.tenth+=usize::from((10.*y-(10.*y).round()).abs()<1e-8);}}
fn main(){
 let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),2,"synchronized ROOT");let root=Path::new(&a[1]);
 let mut data=Vec::new();let mut common:Option<BTreeSet<i64>>=None;
 for id in STATIONS{
  let mut rows=lines(&root.join(id).join("predictions.csv"));assert_eq!(rows.next().unwrap(),"origin,lead,target,persistence,daily,climatology,point,I,L,R,M");
  let mut site:BTreeMap<i64,Vec<[f64;3]>>=BTreeMap::new();
  for l in rows{let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),11);let t=p[0].parse::<i64>().unwrap();let h=p[1].parse::<usize>().unwrap();let v=site.entry(t).or_default();assert_eq!(h,v.len()+1);v.push([n(p[2]),n(p[6]),n(p[4])]);}
  assert!(!site.is_empty()&&site.values().all(|x|x.len()==24));let keys=site.keys().copied().collect::<BTreeSet<_>>();
  common=Some(match common{None=>keys,Some(old)=>old.intersection(&keys).copied().collect()});data.push(site);
 }
 let common=common.unwrap();assert!(!common.is_empty(),"empty synchronized cohort");
 println!("icao,scope,origins,targets,mae,rmse,daily_mae,skill,integer_c_targets,tenth_c_targets");
 for(id,site)in STATIONS.into_iter().zip(data){
  for(scope,keys)in [("own",site.keys().copied().collect::<BTreeSet<_>>()),("common",common.clone())]{
   let mut acc=Acc::default();for t in &keys{for &[y,p,d] in &site[t]{acc.add(y,p,d);}}
   let n=acc.n as f64;assert!(acc.daily>0.);
   println!("{id},{scope},{},{},{:.12},{:.12},{:.12},{:.12},{},{}",keys.len(),acc.n,acc.abs/n,(acc.sq/n).sqrt(),acc.daily/n,1.-acc.abs/acc.daily,acc.integer,acc.tenth);
  }
 }
}
