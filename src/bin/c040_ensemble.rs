use std::{collections::{BTreeMap,BTreeSet},fs,io::{BufWriter,Write},path::Path};
type Key=Vec<String>;
fn rows(path:&Path,header:&str)->Vec<Key>{
 let data=fs::read_to_string(path).unwrap();let mut lines=data.lines();
 assert_eq!(lines.next().unwrap(),header);
 let n=header.split(',').count();
 lines.map(|line|{let v:Key=line.split(',').map(str::to_owned).collect();assert_eq!(v.len(),n);assert!(!line.contains('"'));v}).collect()
}
fn main(){
 let args:Vec<_>=std::env::args().collect();assert_eq!(args.len(),5);
 let p=Path::new(&args[1]);let membership=Path::new(&args[2]);let support=Path::new(&args[3]);let output=Path::new(&args[4]);
 let mut predictions=BTreeMap::<Key,BTreeMap<String,f64>>::new();
 for r in rows(&p.join("point-predictions.csv"),"target,horizon,family,recipe,origin_et_month,prediction_pp,source"){
  let value:f64=r[5].parse().unwrap();assert!(value.is_finite());
  assert!(predictions.entry(r[..4].to_vec()).or_default().insert(r[4].clone(),value).is_none());
 }
 assert_eq!(predictions.len(),209);assert_eq!(predictions.values().map(|v|v.len()).sum::<usize>(),12162);
 let mut ensembles=BTreeMap::<Key,BTreeMap<Key,f64>>::new();
 for r in rows(membership,"target,horizon,ensemble,family,recipe,weight_num,weight_den"){
  let g=vec![r[0].clone(),r[1].clone(),r[3].clone(),r[4].clone()];
  let num:u32=r[5].parse().unwrap();let den:u32=r[6].parse().unwrap();assert!(num>0&&den>=num&&predictions.contains_key(&g));
  assert!(ensembles.entry(r[..3].to_vec()).or_default().insert(g,num as f64/den as f64).is_none());
 }
 assert_eq!(ensembles.len(),70);assert_eq!(ensembles.values().map(|v|v.len()).sum::<usize>(),1076);
 let mut locked=BTreeMap::<Key,BTreeSet<String>>::new();
 for r in rows(support,"target,horizon,ensemble,origin_et_month"){assert!(locked.entry(r[..3].to_vec()).or_default().insert(r[3].clone()));}
 assert_eq!(locked.len(),70);
 let mut w=BufWriter::new(fs::File::create(output).unwrap());
 writeln!(w,"target,horizon,ensemble,origin_et_month,prediction_pp").unwrap();
 let mut count=0;
 for (e,mem) in &ensembles{
  let total:f64=mem.values().sum();assert!((total-1.0).abs()<1e-12);
  let mut iter=mem.keys();let mut origins:BTreeSet<_>=predictions[iter.next().unwrap()].keys().cloned().collect();
  for g in iter{origins.retain(|o|predictions[g].contains_key(o));}
  assert_eq!(&origins,&locked[e]);
  for o in origins{let v=mem.iter().map(|(g,w)|w*predictions[g][&o]).sum::<f64>();assert!(v.is_finite());writeln!(w,"{},{},{},{},{:.17e}",e[0],e[1],e[2],o,v).unwrap();count+=1;}
 }
 w.flush().unwrap();assert_eq!(count,3700);println!("PASS 70 1076 {count}");
}
