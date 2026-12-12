// C045 prediction-only hybrid construction from frozen component memberships.
use std::{collections::BTreeMap,fs,io::{BufWriter,Write},path::Path};
type K=Vec<String>;
fn rows(p:&Path)->Vec<K>{fs::read_to_string(p).unwrap().lines().skip(1).map(|l|l.split(',').map(str::to_owned).collect()).collect()}
fn main(){
 let a:Vec<_>=std::env::args().collect();let p=Path::new(&a[1]);let o=Path::new(&a[2]);fs::create_dir_all(o).unwrap();
 let mut pred=BTreeMap::<K,BTreeMap<String,f64>>::new();
 let header=fs::read_to_string(p.join("point-predictions.csv")).unwrap();let h:Vec<_>=header.lines().next().unwrap().split(',').collect();
 for r in rows(&p.join("point-predictions.csv")){
 let get=|s:&str|r[h.iter().position(|x|*x==s).unwrap()].clone();
 let k=vec![get("target"),get("horizon"),get("family"),get("recipe")];let v=get("prediction_pp").parse::<f64>().unwrap();assert!(v.is_finite());assert!(pred.entry(k).or_default().insert(get("origin_et_month"),v).is_none());
 }
 for r in rows(Path::new("results/C044/m01/predictions.csv")){if r[2]!="assessment"{continue}let k=vec![r[0].clone(),r[1].clone(),"wavelet".into(),r[4].clone()];let v=r[5].parse::<f64>().unwrap();assert!(v.is_finite());assert!(pred.entry(k).or_default().insert(r[3].clone(),v).is_none());}
 let mut members=BTreeMap::<K,Vec<(K,f64)>>::new();
 for r in rows(Path::new("results/C045/m00/membership.csv")){members.entry(r[..4].to_vec()).or_default().push((vec![r[0].clone(),r[1].clone(),r[4].clone(),r[5].clone()],r[6].parse::<f64>().unwrap()/r[7].parse::<f64>().unwrap()));}
 assert_eq!(members.len(),40);
 let mut components=BTreeMap::<K,BTreeMap<String,f64>>::new();
 let mut cw=BufWriter::new(fs::File::create(o.join("components.csv")).unwrap());writeln!(cw,"target,horizon,family,recipe,origin_et_month,prediction_pp").unwrap();
 for (k,m) in &members{assert!((m.iter().map(|x|x.1).sum::<f64>()-1.).abs()<1e-12);let mut v=BTreeMap::new();for d in pred[&m[0].0].keys(){if m.iter().all(|(s,_)|pred[s].contains_key(d)){let y=m.iter().map(|(s,w)|pred[s][d]*w).sum::<f64>();v.insert(d.clone(),y);writeln!(cw,"{},{},{},{},{},{:.17e}",k[0],k[1],k[2],k[3],d,y).unwrap();}}components.insert(k.clone(),v);}
 let mut weights=BTreeMap::<K,BTreeMap<String,f64>>::new();
 for r in rows(Path::new("results/C045/m01/weights.csv")){if r[3]=="FINAL"{assert!(weights.entry(r[..3].to_vec()).or_default().insert(r[5].clone(),r[6].parse().unwrap()).is_none());}}
 assert_eq!(weights.len(),40);
 let mut pw=BufWriter::new(fs::File::create(o.join("ensemble-predictions.csv")).unwrap());writeln!(pw,"target,horizon,ensemble,origin_et_month,prediction_pp").unwrap();
 let mut sw=BufWriter::new(fs::File::create(o.join("support.csv")).unwrap());writeln!(sw,"target,horizon,ensemble,n").unwrap();
 let(mut groups,mut count)=(0,0);
 for(k,w)in weights{let(base,aug)=k[2].rsplit_once('_').unwrap();let b=&components[&vec![k[0].clone(),k[1].clone(),"base".into(),base.into()]];let z=&components[&vec![k[0].clone(),k[1].clone(),"augmentation".into(),aug.into()]];assert!((w["base"]+w["augmentation"]-1.).abs()<1e-12);
 for(mode,alpha,beta)in [("equal",0.5,0.5),("stack",w["base"],w["augmentation"])]{let name=format!("{}_{}",k[2],mode);let mut n=0;for(d,x)in b{if let Some(y)=z.get(d){writeln!(pw,"{},{},{},{},{:.17e}",k[0],k[1],name,d,alpha*x+beta*y).unwrap();n+=1;}}assert!(n>0);writeln!(sw,"{},{},{},{}",k[0],k[1],name,n).unwrap();groups+=1;count+=n;}
 }
 assert_eq!(groups,80);cw.flush().unwrap();pw.flush().unwrap();sw.flush().unwrap();println!("PASS {groups} {count}");
}
