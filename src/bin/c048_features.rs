//! C048 causal volatility features; no assessment features and no row-level publication.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
const START:i64=1577836800;
const TRAIN:i64=1578441600;
const DEV:i64=1704067200;
const END:i64=1735689600;
const H:[usize;4]=[1,6,24,168];
const HISTORY:usize=2016;
fn load(path:&Path)->Vec<Option<f64>>{
 let mut b=vec![None;((END-START)/300) as usize];
 let mut last=None;
 for (i,line) in BufReader::new(File::open(path).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,"open_epoch,close,quote_volume,trades");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),4);
  let t:i64=x[0].parse().unwrap();if t>=END{break}
  assert!(t>=START&&(t-START)%300==0&&last.map_or(true,|v|t>v));last=Some(t);
  let j=((t-START)/300)as usize;let c:f64=x[1].parse().unwrap();assert!(c.is_finite()&&c>0.);
  assert!(b[j].is_none());b[j]=Some(c);
 }b
}
fn returns(b:&[Option<f64>])->Vec<Option<f64>>{
 let mut r=vec![None;b.len()];
 for i in 1..b.len(){if let(Some(a),Some(c))=(b[i-1],b[i]){let x=(c/a).ln();assert!(x.is_finite());r[i]=Some(x);}}r
}
fn calibration(r:&[Option<f64>])->(usize,f64){
 let a=((TRAIN-START)/300-1)as usize;let z=((DEV-START)/300-1)as usize;
 let mut n=0;let mut sum=0.;
 for v in r[a..z].iter().flatten(){n+=1;sum+=v*v;}
 assert!(n>0&&sum.is_finite()&&sum>0.);(n,sum/n as f64)
}
fn window(r:&[f64],initial:f64,last:f64)->[f64;4]{
 let mut rv=0.;let mut neg=0.;let mut bip=0.;
 for (i,&v) in r.iter().enumerate(){let sq=v*v;rv+=sq;if v<0.{neg+=sq;}if i>0{bip+=(v*r[i-1]).abs();}}
 [(last/initial).ln(),rv,neg,(rv-std::f64::consts::FRAC_PI_2*bip).max(0.)]
}
fn states(r:&[f64],m:f64)->[f64;4]{
 assert_eq!(r.len(),HISTORY);
 let d1=(-std::f64::consts::LN_2/12.).exp();
 let d2=(-std::f64::consts::LN_2/288.).exp();
 let mut e1=r[0]*r[0];let mut e2=e1;let mut g1=m;let mut g2=m;
 for (i,&v) in r.iter().enumerate(){let q=v*v;if i>0{e1=d1*e1+(1.-d1)*q;e2=d2*e2+(1.-d2)*q;}
  g1=(1.-0.10-0.85)*m+0.10*q+0.85*g1;
  g2=(1.-0.05-0.94)*m+0.05*q+0.94*g2;
 }[e1,e2,g1,g2]
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),5);
 let raw=Path::new(&args[1]);let mut keys:BTreeMap<(String,usize),Vec<(i64,[[f64;2];4])>>=BTreeMap::new();
 for (i,line) in BufReader::new(File::open(&args[2]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
  let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("invalid partition")};
  if x[2]!="1"{continue}
  assert!(x[0]=="BTCUSDT"||x[0]=="ETHUSDT");
  let o:i64=x[3].parse().unwrap();assert!(o>=if p==0{TRAIN}else{DEV});assert!(o+3600<if p==0{DEV}else{END});
  let a=std::array::from_fn(|k|[x[6+4*k].parse::<f64>().unwrap(),x[7+4*k].parse::<f64>().unwrap()]);
  keys.entry((x[0].to_owned(),p)).or_default().push((o,a));
 }
 assert_eq!(keys.len(),4);
 let mut out=BufWriter::new(File::create(&args[3]).unwrap());
 let mut cal=BufWriter::new(File::create(&args[4]).unwrap());
 write!(out,"symbol,partition,origin_epoch").unwrap();
 for h in H{for v in ["return","rv","negative_rv","jump"]{write!(out,",past_{v}_{h}").unwrap();}}
 writeln!(out,",ewma_short,ewma_long,garch_fast,garch_persistent").unwrap();
 writeln!(cal,"symbol,n,mean_sq_return").unwrap();
 let mut total=0;
 for sym in ["BTCUSDT","ETHUSDT"]{
  let b=load(&raw.join(format!("{sym}.csv")));let r=returns(&b);let (n,m)=calibration(&r);
  writeln!(cal,"{sym},{n},{m:.17e}").unwrap();
  for (p,part) in ["train","development"].into_iter().enumerate(){
   let rows=&keys[&(sym.to_owned(),p)];assert_eq!(rows.len(),[32289,8783][p]);
   let mut prev=None;
   for &(o,old) in rows{
    assert!(prev.map_or(true,|v|o>v));prev=Some(o);assert_eq!((o-START)%3600,0);
    let z=((o-START)/300)as usize;let a=z-HISTORY;assert!(a>0);
    let history:Vec<f64>=r[a..z].iter().map(|v|v.unwrap()).collect();
    write!(out,"{sym},{part},{o}").unwrap();
    for (i,h) in H.into_iter().enumerate(){
     let l=h*12;let x=window(&history[HISTORY-l..],b[z-l-1].unwrap(),b[z-1].unwrap());
     for j in 0..2{assert!((x[j]-old[i][j]).abs()<=1e-10+1e-8*old[i][j].abs());}
     assert!(x.iter().all(|v|v.is_finite())&&x[1..].iter().all(|v|*v>=0.));
     for v in x{write!(out,",{v:.17e}").unwrap();}
    }
    if p==0{write!(out,",,,,").unwrap();}else{for v in states(&history,m){assert!(v.is_finite()&&v>=0.);write!(out,",{v:.17e}").unwrap();}}
    writeln!(out).unwrap();total+=1;
   }
  }
 }
 assert_eq!(total,82144);out.flush().unwrap();cal.flush().unwrap();
 println!("PASS_FEATURES 82144 16 4 2 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn adjacent_products_and_signed_return(){
  let x=window(&[-0.1,0.2,-0.3],1.,2.);
  assert!((x[0]-2_f64.ln()).abs()<1e-14);
  assert!((x[1]-0.14).abs()<1e-14);assert!((x[2]-0.10).abs()<1e-14);
  assert!((x[3]-(0.14-std::f64::consts::FRAC_PI_2*0.08)).abs()<1e-14);
 }
 #[test]fn constant_filter_fixed_point(){let r=vec![0.02;HISTORY];for v in states(&r,0.0004){assert!((v-0.0004).abs()<1e-14);}}
 #[test]fn missing_return_endpoints(){assert_eq!(returns(&[Some(1.),None,Some(2.),Some(4.)]),vec![None,None,None,Some(2_f64.ln())]);}
}
