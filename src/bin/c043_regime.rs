use std::{collections::BTreeMap,fs,io::{BufWriter,Write},path::Path};
type Key=Vec<String>;
fn rows(p:&Path)->Vec<Key>{fs::read_to_string(p).unwrap().lines().skip(1).map(|s|s.split(',').map(str::to_owned).collect()).collect()}
fn risks(e:&[Vec<f64>],k:usize)->Vec<f64>{(0..k).map(|i|e.iter().map(|r|r[i]*r[i]).sum::<f64>()/e.len() as f64).collect()}
fn weights(q:&[f64],s:f64)->Vec<f64>{let v:Vec<_>=q.iter().map(|x|1./(x/s+0.1)).collect();let sum=v.iter().sum::<f64>();v.iter().map(|x|x/sum).collect()}
fn main(){let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),5);
let mut err=BTreeMap::<Key,(String,f64)>::new();for r in rows(Path::new(&a[1])){assert!(r[6].as_str()<"2021-01-01");let v:f64=r[7].parse().unwrap();assert!(v.is_finite());assert!(err.insert(r[..6].to_vec(),(r[6].clone(),v)).is_none());}
let mut pools=BTreeMap::<Key,BTreeMap<String,Vec<String>>>::new();for r in rows(Path::new(&a[2])){assert_eq!(r[5],"1");pools.entry(r[..3].to_vec()).or_default().entry(r[3].clone()).or_default().push(r[4].clone());}assert_eq!(pools.len(),20);
let mut dev=BTreeMap::<Key,Vec<Key>>::new();for r in rows(Path::new(&a[3])){if r[3]=="development"{assert!(r[5].as_str()<"2021-01-01");dev.entry(r[..2].to_vec()).or_default().push(r);}}
assert_eq!(dev.values().map(|r|r.len()).sum::<usize>(),838);let out=Path::new(&a[4]);fs::create_dir_all(out).unwrap();
let mut w=BufWriter::new(fs::File::create(out.join("weights.csv")).unwrap());let mut f=BufWriter::new(fs::File::create(out.join("vectors.csv")).unwrap());
writeln!(w,"target,horizon,pool,scheme,regime,family,global_mse,local_mse,weight").unwrap();writeln!(f,"target,horizon,pool,scheme,regime,n,global_n,scale,status").unwrap();let(mut vectors,mut local,mut fallback,mut equivalent)=(0,0,0,0);
for(p,m)in pools{let t=&p[0];let h=&p[1];let pool=&p[2];let rr=&dev[&p[..2]];let k=m.len();let e:Vec<Vec<f64>>=rr.iter().map(|r|m.iter().map(|(family,recipes)|recipes.iter().map(|recipe|{let key=vec![t.clone(),h.clone(),family.clone(),recipe.clone(),r[4].clone(),r[2].clone()];let(d,v)=&err[&key];assert_eq!(d,&r[5]);*v}).sum::<f64>()/recipes.len()as f64).collect()).collect();
let q=risks(&e,k);let s=(q.iter().sum::<f64>()/k as f64).max(1e-12);let g=weights(&q,s);
for(scheme,regimes,col)in [("global",vec!["all"],9),("level",vec!["negative","low","high","missing"],9),("volatility",vec!["low","high","missing"],10)]{
for reg in regimes{let sub:Vec<_>=rr.iter().zip(&e).filter(|(r,_)|scheme=="global"||r[col]==reg).map(|(_,v)|v.clone()).collect();let n=sub.len();let qr=if n>0{Some(risks(&sub,k))}else{None};
let (v,status)=if scheme=="global"{(g.clone(),"global")}else if reg=="missing"||n<12{fallback+=1;(g.clone(),"fallback")}else if n==e.len(){equivalent+=1;(g.clone(),"global_equivalent")}else{local+=1;let l=weights(qr.as_ref().unwrap(),s);(l.iter().zip(&g).map(|(x,y)|(n as f64*x+24.*y)/(n as f64+24.)).collect(),"local")};
assert!((v.iter().sum::<f64>()-1.).abs()<1e-12&&v.iter().all(|x|x.is_finite()&&*x>0.));vectors+=1;
writeln!(f,"{t},{h},{pool},{scheme},{reg},{n},{},{s:.17e},{status}",e.len()).unwrap();
for(i,name)in m.keys().enumerate(){let ql=qr.as_ref().map(|x|format!("{:.17e}",x[i])).unwrap_or_default();writeln!(w,"{t},{h},{pool},{scheme},{reg},{name},{:.17e},{ql},{:.17e}",q[i],v[i]).unwrap();}
}}}
w.flush().unwrap();f.flush().unwrap();assert_eq!((vectors,local,fallback,equivalent),(160,70,60,10));println!("PASS {vectors} {local} {fallback} {equivalent}");}
