//! C046 causal panel: closed-bar historical convention; ephemeral output only.
use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
const START:i64=1577836800;
const END:i64=1796083200;
const HS:[usize;4]=[1,6,24,168];
const PARTS:[(&str,i64,i64,i64);3]=[
 ("train",1578441600,1704067200,1704067200),
 ("development",1704067200,1735689600,1735689600),
 ("assessment",1735689600,1795478400,1796083200)];
#[derive(Clone,Copy,Default)]
struct Bar { close:f64, quote:f64, trades:u64, valid:bool }
#[derive(Clone,Copy,Default)]
struct Prefix { rv:f64, quote:f64, trades:u64, missing:usize }
fn load(path:&Path)->Vec<Bar>{
 let n=((END-START)/300) as usize;
 let mut bars=vec![Bar::default();n];
 let f=BufReader::new(File::open(path).unwrap());
 let mut last=None;
 for (i,line) in f.lines().enumerate(){
  let l=line.unwrap();if i==0 {assert_eq!(l,"open_epoch,close,quote_volume,trades");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),4);
  let t:i64=x[0].parse().unwrap();assert!(t>=START&&t<END&&(t-START)%300==0);
  assert!(last.map_or(true,|v|t>v));last=Some(t);
  let j=((t-START)/300) as usize;
  let close:f64=x[1].parse().unwrap();let quote:f64=x[2].parse().unwrap();let trades:u64=x[3].parse().unwrap();
  assert!(close.is_finite()&&close>0.0&&quote.is_finite()&&quote>=0.0);
  assert!(!bars[j].valid);bars[j]=Bar{close,quote,trades,valid:true};
 }
 bars
}
fn prefixes(b:&[Bar])->Vec<Prefix>{
 let mut p=Vec::with_capacity(b.len()+1);p.push(Prefix::default());
 for (i,x) in b.iter().enumerate(){
  let prev=p[i];let mut q=prev;
  if x.valid {q.quote+=x.quote;q.trades=q.trades.checked_add(x.trades).unwrap();}
  else {q.missing+=1;}
  if i>0&&x.valid&&b[i-1].valid {let r=(x.close/b[i-1].close).ln();q.rv+=r*r;}
  p.push(q);
 }p
}
fn stats(b:&[Bar],p:&[Prefix],a:usize,z:usize)->(f64,f64,f64,u64){
 assert!(a>0&&z>a&&z<=b.len());
 assert_eq!(p[z].missing,p[a-1].missing);
 let r=(b[z-1].close/b[a-1].close).ln();
 let rv=p[z].rv-p[a].rv;let v=p[z].quote-p[a].quote;let n=p[z].trades-p[a].trades;
 assert!(r.is_finite()&&rv.is_finite()&&rv>=0.0&&v.is_finite()&&v>=0.0);
 (r,rv,v,n)
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),3);
 let raw=Path::new(&args[1]);let mut out=BufWriter::new(File::create(&args[2]).unwrap());
 write!(out,"symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc").unwrap();
 for h in HS {for v in ["return","rv","quote","trades"] {write!(out,",past_{v}_{h}").unwrap();}}
 writeln!(out,",future_return,future_rv,future_quote,future_trades").unwrap();
 for sym in ["BTCUSDT","ETHUSDT"] {
  let b=load(&raw.join(format!("{sym}.csv")));let p=prefixes(&b);
  for (part,first,last,cutoff) in PARTS {
   for h in HS {let mut o=first;while o<last {
    let end=o+h as i64*3600;
    if o-168*3600-300>=START&&end<cutoff&&end<=END {
     let i=((o-START)/300) as usize;let z=i+h*12;let a=i-168*12-1;
     if p[z].missing==p[a].missing {
      let hour=(o/3600)%24;let weekday=(o/86400+3)%7;
      write!(out,"{sym},{part},{h},{o},{hour},{weekday}").unwrap();
      for k in HS {let (r,rv,v,n)=stats(&b,&p,i-k*12,i);write!(out,",{r:.17e},{rv:.17e},{v:.17e},{n}").unwrap();}
      let (r,rv,v,n)=stats(&b,&p,i,z);
      writeln!(out,",{r:.17e},{rv:.17e},{v:.17e},{n}").unwrap();
     }
    }o+=3600;
   }}
  }
 }
 out.flush().unwrap();
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn closed_bar_endpoint_and_gap(){
  let b=vec![Bar{close:1.,quote:2.,trades:3,valid:true},Bar{close:2.,quote:4.,trades:5,valid:true},Bar{close:4.,quote:8.,trades:9,valid:true}];
  let p=prefixes(&b);let (r,rv,v,n)=stats(&b,&p,1,3);
  assert!((r-4_f64.ln()).abs()<1e-14);assert!((rv-2.*2_f64.ln().powi(2)).abs()<1e-14);assert_eq!((v,n),(12.,14));
  let mut g=b;g[1].valid=false;let q=prefixes(&g);assert_eq!(q[3].missing-q[0].missing,1);
 }
}
