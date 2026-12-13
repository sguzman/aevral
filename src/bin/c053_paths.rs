//! C053 causal path statistics and targets, no assessment values.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
const START:i64=1577836800;
const TRAIN:i64=1578441600;
const DEV:i64=1704067200;
const END:i64=1735689600;
const H:[usize;4]=[1,6,24,168];
const N:[[usize;4];2]=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
const SYM:[&str;2]=["BTCUSDT","ETHUSDT"];
const PART:[&str;2]=["train","development"];
#[derive(Clone,Copy,Debug)]
struct Panel{past:[[f64;2];4],future:f64}
#[derive(Clone,Copy,Debug)]
struct PathStats{r:f64,d:f64,j:f64}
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
fn near(a:f64,b:f64){assert!(a.is_finite()&&b.is_finite()&&(a-b).abs()<=1e-10+1e-8*b.abs(),"numerical mismatch");}
fn window(b:&[Option<f64>])->PathStats{
 assert!(b.len()>=2);
 let first=b[0].expect("missing starting close");assert!(first.is_finite()&&first>0.);
 let(mut peak,mut prev,mut ratio,mut j)=(first,first,1.0_f64,0.0_f64);
 for v in &b[1..]{
  let c=v.expect("missing path close");assert!(c.is_finite()&&c>0.);
  peak=peak.max(c);ratio=ratio.max(peak/c);j=j.max((c/prev).ln().abs());prev=c;
 }
 let r=(prev/first).ln();let d=ratio.ln();
 assert!(r.is_finite()&&d.is_finite()&&j.is_finite()&&d>=0.&&j>=0.);
 PathStats{r,d,j}
}
fn trailing(b:&[Option<f64>],z:usize,h:usize)->PathStats{assert!(z>12*h&&z<=b.len());window(&b[z-12*h-1..z])}
fn future(b:&[Option<f64>],z:usize,h:usize)->PathStats{assert!(z>0&&z+12*h<=b.len());window(&b[z-1..z+12*h])}
fn panel_header()->String{
 let mut s=String::from("symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc");
 for h in H{for v in ["return","rv","quote","trades"]{s.push_str(&format!(",past_{v}_{h}"));}}
 s.push_str(",future_return,future_rv,future_quote,future_trades");s
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),5,"raw_directory panel features targets");
 let raw=Path::new(&args[1]);let mut keys:BTreeMap<(usize,usize,usize,i64),Panel>=BTreeMap::new();
 let mut last=[[[None;4];2];2];
 for(i,line)in BufReader::new(File::open(&args[2]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,panel_header());continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
  let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
  let s=SYM.iter().position(|&v|v==x[0]).unwrap();
  let h=x[2].parse::<usize>().unwrap();let k=H.iter().position(|&v|v==h).unwrap();
  let o:i64=x[3].parse().unwrap();let(lo,hi)=if p==0{(TRAIN,DEV)}else{(DEV,END)};
  assert!(o%3600==0&&o>=lo&&o+h as i64*3600<hi);
  assert_eq!(x[4].parse::<i64>().unwrap(),(o/3600)%24);assert_eq!(x[5].parse::<i64>().unwrap(),(o/86400+3)%7);
  assert!(last[s][p][k].map_or(true,|v|o>v));last[s][p][k]=Some(o);
  let a=Panel{past:std::array::from_fn(|j|[x[6+4*j].parse().unwrap(),x[7+4*j].parse().unwrap()]),future:x[22].parse().unwrap()};
  assert!(a.future.is_finite()&&a.past.iter().all(|v|v[0].is_finite()&&v[1].is_finite()&&v[1]>=0.));
  assert!(keys.insert((s,p,k,o),a).is_none());
 }
 assert_eq!(keys.len(),322528);
 let mut fs=BufWriter::new(File::create(&args[3]).unwrap());
 let mut ts=BufWriter::new(File::create(&args[4]).unwrap());
 write!(fs,"symbol,partition,origin_epoch").unwrap();for h in H{for v in ["return","rv","drawdown","large_move"]{write!(fs,",past_{v}_{h}").unwrap();}}writeln!(fs).unwrap();
 writeln!(ts,"symbol,partition,horizon_hours,origin_epoch,future_return,future_drawdown,future_large_move").unwrap();
 let(mut nf,mut nt)=(0,0);
 for(s,sym)in SYM.into_iter().enumerate(){
  let b=load(&raw.join(format!("{sym}.csv")));
  for p in 0..2{
   let mut cache:BTreeMap<i64,[[f64;4];4]>=BTreeMap::new();
   for (&(_,_,_,o),v) in keys.range((s,p,0,i64::MIN)..=(s,p,0,i64::MAX)){
    assert!(keys.contains_key(&(1-s,p,0,o)));
    let z=((o-START)/300)as usize;
    let f=std::array::from_fn(|j|{
     let q=trailing(&b,z,H[j]);near(q.r,v.past[j][0]);[v.past[j][0],v.past[j][1],q.d,q.j]
    });
    assert!(cache.insert(o,f).is_none());write!(fs,"{sym},{},{o}",PART[p]).unwrap();
    for row in f{for v in row{write!(fs,",{v:.17e}").unwrap();}}writeln!(fs).unwrap();nf+=1;
   }
   assert_eq!(cache.len(),N[p][0]);
   for(k,h)in H.into_iter().enumerate(){
    let mut count=0;
    for (&(_,_,_,o),v) in keys.range((s,p,k,i64::MIN)..=(s,p,k,i64::MAX)){
     assert!(keys.contains_key(&(1-s,p,k,o)));
     let f=cache.get(&o).expect("missing 1h origin");
     for j in 0..4{assert_eq!(f[j][..2],v.past[j]);}
     if p==1{assert_eq!(o,DEV+3600*count as i64);}
     let z=((o-START)/300)as usize;let q=future(&b,z,h);near(q.r,v.future);
     writeln!(ts,"{sym},{},{h},{o},{:.17e},{:.17e},{:.17e}",PART[p],v.future,q.d,q.j).unwrap();
     count+=1;nt+=1;
    }
    assert_eq!(count,N[p][k]);
   }
  }
 }
 assert_eq!((nf,nt),(82144,322528));fs.flush().unwrap();ts.flush().unwrap();
 println!("PASS_TAIL_PATHS 82144 322528 1314304 967584 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn monotone_paths(){let a=window(&[Some(1.),Some(2.),Some(4.)]);near(a.r,4_f64.ln());assert_eq!(a.d,0.);near(a.j,2_f64.ln());let b=window(&[Some(4.),Some(2.),Some(1.)]);near(b.r,0.25_f64.ln());near(b.d,4_f64.ln());near(b.j,2_f64.ln());}
 #[test]fn recovery(){let q=window(&[Some(2.),Some(4.),Some(1.),Some(4.)]);near(q.r,2_f64.ln());near(q.d,4_f64.ln());near(q.j,4_f64.ln());}
 #[test]fn flat(){let q=window(&[Some(2.);13]);assert_eq!((q.r,q.d,q.j),(0.,0.,0.));}
 #[test]#[should_panic(expected="missing path close")]fn gap(){window(&[Some(1.),None,Some(2.)]);}
 #[test]fn endpoints(){let mut a=vec![Some(1.);26];a[0]=Some(2.);a[12]=Some(4.);a[24]=Some(8.);a[25]=None;let p=trailing(&a,13,1);near(p.r,2_f64.ln());near(p.d,2_f64.ln());let q=future(&a,13,1);near(q.r,2_f64.ln());near(q.d,4_f64.ln());}
}
