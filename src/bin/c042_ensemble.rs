use std::{collections::{BTreeMap,BTreeSet},fs,io::{BufWriter,Write},path::Path};
type Key=Vec<String>;
fn rows(p:&Path,header:&str)->Vec<Key>{let data=fs::read_to_string(p).unwrap();let mut l=data.lines();assert_eq!(l.next().unwrap(),header);let n=header.split(',').count();l.map(|s|{let r:Key=s.split(',').map(str::to_owned).collect();assert_eq!(r.len(),n);r}).collect()}
fn main(){let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),5);let mut p=BTreeMap::<Key,BTreeMap<String,f64>>::new();
for r in rows(&Path::new(&a[1]).join("point-predictions.csv"),"target,horizon,family,recipe,origin_et_month,prediction_pp,source"){let v:f64=r[5].parse().unwrap();assert!(v.is_finite());assert!(p.entry(r[..4].to_vec()).or_default().insert(r[4].clone(),v).is_none());}
assert_eq!(p.len(),209);assert_eq!(p.values().map(|x|x.len()).sum::<usize>(),12162);
let mut m=BTreeMap::<Key,BTreeMap<Key,f64>>::new();for r in rows(Path::new(&a[2]),"target,horizon,ensemble,family,recipe,weight"){let g=vec![r[0].clone(),r[1].clone(),r[3].clone(),r[4].clone()];let v:f64=r[5].parse().unwrap();assert!(v.is_finite()&&v>=0.&&p.contains_key(&g));assert!(m.entry(r[..3].to_vec()).or_default().insert(g,v).is_none());}
assert_eq!(m.len(),134);assert_eq!(m.values().map(|x|x.len()).sum::<usize>(),493);
let mut k=BTreeMap::<Key,BTreeSet<String>>::new();for r in rows(Path::new(&a[3]),"target,horizon,ensemble,origin_et_month"){assert!(k.entry(r[..3].to_vec()).or_default().insert(r[3].clone()));}
assert_eq!(k.len(),m.len());let mut w=BufWriter::new(fs::File::create(&a[4]).unwrap());writeln!(w,"target,horizon,ensemble,origin_et_month,prediction_pp").unwrap();let mut n=0;
for(e,mem)in m{assert!((mem.values().sum::<f64>()-1.).abs()<1e-12);let mut it=mem.keys();let mut o:BTreeSet<_>=p[it.next().unwrap()].keys().cloned().collect();for g in it{o.retain(|x|p[g].contains_key(x));}assert_eq!(o,k[&e]);for x in o{let v=mem.iter().map(|(g,b)|b*p[g][&x]).sum::<f64>();assert!(v.is_finite());writeln!(w,"{},{},{},{},{:.17e}",e[0],e[1],e[2],x,v).unwrap();n+=1;}}
w.flush().unwrap();assert_eq!(n,7709);println!("PASS 134 493 {n}");}
