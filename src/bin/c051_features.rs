//! C051 aligned five-minute realized covariance features and targets, no assessment.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
const START:i64=1577836800;
const TRAIN:i64=1578441600;
const DEV:i64=1704067200;
const END:i64=1735689600;
const H:[usize;4]=[1,6,24,168];
const PART:[&str;2]=["train","development"];
const N:[[usize;4];2]=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
#[derive(Clone,Copy,Debug)]
struct Panel{past:[f64;4],future:f64}
fn load(path:&Path)->Vec<Option<f64>>{
 let mut b=vec![None;((END-START)/300)as usize];let mut last=None;
 for(i,line)in BufReader::new(File::open(path).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,"open_epoch,close,quote_volume,trades");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),4);
  let t:i64=x[0].parse().unwrap();if t>=END{break}
  assert!(t>=START&&(t-START)%300==0&&last.map_or(true,|v|t>v));last=Some(t);
  let k=((t-START)/300)as usize;let c:f64=x[1].parse().unwrap();
  assert!(c.is_finite()&&c>0.&&b[k].is_none());b[k]=Some(c);
 }b
}
fn pairs(a:&[Option<f64>],b:&[Option<f64>])->Vec<Option<[f64;2]>>{
 assert_eq!(a.len(),b.len());let mut r=vec![None;a.len()];
 for i in 1..a.len(){
  if let(Some(x0),Some(x1),Some(y0),Some(y1))=(a[i-1],a[i],b[i-1],b[i]){
   let v=[(x1/x0).ln(),(y1/y0).ln()];assert!(v.iter().all(|v|v.is_finite()));r[i]=Some(v);
  }
 }r
}
fn near(a:f64,b:f64){assert!(a.is_finite()&&b.is_finite()&&(a-b).abs()<=1e-10+1e-8*b.abs(),"numerical mismatch");}
fn window(r:&[Option<[f64;2]>])->[f64;4]{
 assert!(!r.is_empty());let(mut a,mut b,mut c,mut xy,mut yx)=(0.,0.,0.,0.,0.);let mut prev:Option<[f64;2]>=None;
 for v in r{
  let [x,y]=v.expect("missing joint return");a+=x*x;b+=y*y;c+=x*y;
  if let Some([px,py])=prev{xy+=px*y;yx+=py*x;}prev=Some([x,y]);
 }
 let den=(a*b).sqrt();assert!(a>=0.&&b>=0.&&c.abs()<=den+1e-10+1e-8*den);
 let d=if a>0.&&b>0.{(xy/den).clamp(-1.,1.)-(yx/den).clamp(-1.,1.)}else{0.};
 let v=[a,b,c,d];assert!(v.iter().all(|v|v.is_finite())&&d.abs()<=2.);v
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),5);
 let raw=Path::new(&args[1]);let mut keys:BTreeMap<(usize,usize,usize,i64),Panel>=BTreeMap::new();
 for(i,line)in BufReader::new(File::open(&args[2]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
  let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
  let s=match x[0]{"BTCUSDT"=>0,"ETHUSDT"=>1,_=>panic!("symbol")};
  let h=x[2].parse::<usize>().unwrap();let k=H.iter().position(|&v|v==h).unwrap();
  let o:i64=x[3].parse().unwrap();assert!(o%3600==0&&o>=if p==0{TRAIN}else{DEV});
  assert!(o+h as i64*3600<if p==0{DEV}else{END});
  let a=Panel{past:std::array::from_fn(|j|x[7+4*j].parse().unwrap()),future:x[23].parse().unwrap()};
  assert!(a.past.iter().chain(std::iter::once(&a.future)).all(|v|v.is_finite()&&*v>=0.));
  assert!(keys.insert((s,p,k,o),a).is_none());
 }
 assert_eq!(keys.len(),322528);
 let a=load(&raw.join("BTCUSDT.csv"));let b=load(&raw.join("ETHUSDT.csv"));let r=pairs(&a,&b);
 let mut fs=BufWriter::new(File::create(&args[3]).unwrap());let mut ts=BufWriter::new(File::create(&args[4]).unwrap());
 write!(fs,"partition,origin_epoch").unwrap();for h in H{for v in ["a","b","c","d"]{write!(fs,",past_{v}_{h}").unwrap();}}writeln!(fs).unwrap();
 writeln!(ts,"partition,horizon_hours,origin_epoch,future_a,future_b,future_c").unwrap();
 let mut features:BTreeMap<(usize,i64),[[f64;4];4]>=BTreeMap::new();
 let(mut nf,mut nt)=(0,0);
 for p in 0..2{
  for (&(_,_,_,o),v) in keys.range((0,p,0,i64::MIN)..=(0,p,0,i64::MAX)){
   let other=keys.get(&(1,p,0,o)).expect("missing paired panel key");let z=((o-START)/300)as usize;assert!(z>2016);
   let f=std::array::from_fn(|j|window(&r[z-12*H[j]..z]));
   for j in 0..4{near(f[j][0],v.past[j]);near(f[j][1],other.past[j]);}
   assert!(features.insert((p,o),f).is_none());write!(fs,"{},{o}",PART[p]).unwrap();
   for row in f{for v in row{write!(fs,",{v:.17e}").unwrap();}}writeln!(fs).unwrap();nf+=1;
  }
  for(k,h)in H.into_iter().enumerate(){
   let mut count=0;
   for (&(_,_,_,o),v) in keys.range((0,p,k,i64::MIN)..=(0,p,k,i64::MAX)){
    let other=keys.get(&(1,p,k,o)).expect("missing paired panel key");
    let f=features.get(&(p,o)).expect("missing h1 feature");
    for j in 0..4{near(f[j][0],v.past[j]);near(f[j][1],other.past[j]);}
    let z=((o-START)/300)as usize;let q=window(&r[z..z+12*h]);
    near(q[0],v.future);near(q[1],other.future);
    writeln!(ts,"{},{h},{o},{:.17e},{:.17e},{:.17e}",PART[p],q[0],q[1],q[2]).unwrap();count+=1;nt+=1;
   }
   assert_eq!(count,N[p][k]);
   assert_eq!(keys.range((1,p,k,i64::MIN)..=(1,p,k,i64::MAX)).count(),count);
  }
 }
 assert_eq!(nf,41072);assert_eq!(nt,161264);fs.flush().unwrap();ts.flush().unwrap();
 println!("PASS_COV_FEATURES 41072 161264 657152 483792 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn aligned_missing(){let a=[Some(1.),Some(2.),None,Some(4.),Some(8.)];let b=[Some(1.),Some(1.),Some(2.),Some(2.),Some(1.)];let r=pairs(&a,&b);assert_eq!(r[0],None);assert_eq!(r[2],None);assert_eq!(r[3],None);near(r[1].unwrap()[0],2_f64.ln());near(r[4].unwrap()[1],0.5_f64.ln());}
 #[test]fn lag_and_matrix(){let r=[Some([1.,2.]),Some([3.,4.]),Some([-1.,1.])];let q=window(&r);near(q[0],11.);near(q[1],21.);near(q[2],13.);near(q[3],(7.-2.)/231_f64.sqrt());}
 #[test]fn single_and_zero(){assert_eq!(window(&[Some([0.,2.])]),[0.,4.,0.,0.]);assert_eq!(window(&[Some([1.,-1.])]),[1.,1.,-1.,0.]);}
}
