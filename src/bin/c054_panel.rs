//! C054 causal spot–futures panel: frozen C046 prefix arithmetic; ephemeral output only.
use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
const START:i64=1577836800;
const END:i64=1735689600;
const HS:[usize;4]=[1,6,24,168];
const PARTS:[(&str,i64,i64,i64);2]=[
 ("train",1578441600,1704067200,1704067200),
 ("development",1704067200,1735689600,1735689600)];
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
fn load_future(path:&Path,trade:bool)->Vec<Bar>{
 let mut b=vec![Bar::default();((END-START)/3600) as usize];
 let mut lines=BufReader::new(File::open(path).unwrap()).lines();
 assert_eq!(lines.next().unwrap().unwrap(),if trade {"origin_epoch,close,quote_volume,trades"}else{"origin_epoch,close"});
 let mut last=START;
 for line in lines {
  let l=line.unwrap();let x:Vec<_>=l.split(',').collect();
  assert_eq!(x.len(),if trade{4}else{2});
  let t:i64=x[0].parse().unwrap();
  assert!(t>last&&t<=END&&(t-START)%3600==0);last=t;
  let close:f64=x[1].parse().unwrap();
  let quote:f64=if trade{x[2].parse().unwrap()}else{0.};
  let trades:u64=if trade{x[3].parse().unwrap()}else{0};
  assert!(close.is_finite()&&close>0.&&quote.is_finite()&&quote>=0.);
  let j=((t-START)/3600-1) as usize;
  assert!(!b[j].valid);b[j]=Bar{close,quote,trades,valid:true};
 }b
}
fn features(s:Bar,t:Bar,m:Bar,x:Bar)->Option<(f64,f64,f64,f64,u64)>{
 assert!(s.valid);
 if !(t.valid&&m.valid&&x.valid){return None}
 let a=(t.close/s.close).ln();let b=(m.close/x.close).ln();let c=(m.close/s.close).ln();
 assert!(a.is_finite()&&b.is_finite()&&c.is_finite());
 Some((a,b,c,t.quote,t.trades))
}
fn main(){
 use std::fmt::Write as FmtWrite;
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),6);
 let raw=Path::new(&args[1]);let fut=Path::new(&args[2]);
 let mut natural=BufWriter::new(File::create(&args[3]).unwrap());
 let mut matched=BufWriter::new(File::create(&args[4]).unwrap());
 let mut coverage=BufWriter::new(File::create(&args[5]).unwrap());
 let mut header=String::from("symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc");
 for h in HS {for v in ["return","rv","quote","trades"] {write!(header,",past_{v}_{h}").unwrap();}}
 header.push_str(",future_return,future_rv,future_quote,future_trades");
 writeln!(natural,"{header}").unwrap();
 writeln!(matched,"{header},trade_spot_log_basis,mark_index_log_spread,mark_spot_log_spread,futures_quote_1,futures_trades_1").unwrap();
 writeln!(coverage,"symbol,partition,horizon_hours,natural_n,matched_n,excluded_n,missing_trade_n,missing_mark_n,missing_index_n").unwrap();
 let expected=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
 let (mut total,mut total_match,mut groups)=(0usize,0usize,0usize);
 let (mut spot_count,mut futures_count,mut intersection)=(0usize,0usize,0usize);
 let mut partition_counts=[0usize;2];
 for sym in ["BTCUSDT","ETHUSDT"] {
  let b=load(&raw.join(format!("{sym}.csv")));let p=prefixes(&b);
  spot_count+=b.iter().filter(|v|v.valid).count();
  let t=load_future(&fut.join(format!("{sym}-klines.csv")),true);
  let m=load_future(&fut.join(format!("{sym}-markPriceKlines.csv")),false);
  let x=load_future(&fut.join(format!("{sym}-indexPriceKlines.csv")),false);
  futures_count+=[&t,&m,&x].iter().map(|a|a.iter().filter(|v|v.valid).count()).sum::<usize>();
  intersection+=(0..t.len()).filter(|&j|t[j].valid&&m[j].valid&&x[j].valid).count();
  for (pi,(part,first,last,cutoff)) in PARTS.into_iter().enumerate() {
   for (hi,h) in HS.into_iter().enumerate() {
    let (mut n,mut k,mut mt,mut mm,mut mi)=(0usize,0usize,0usize,0usize,0usize);
    let mut o=first;while o<last {
     let end=o+h as i64*3600;
     if o-168*3600-300>=START&&end<cutoff&&end<=END {
      let i=((o-START)/300) as usize;let z=i+h*12;let a=i-168*12-1;
      if p[z].missing==p[a].missing {
       let hour=(o/3600)%24;let weekday=(o/86400+3)%7;
       let mut row=format!("{sym},{part},{h},{o},{hour},{weekday}");
       for h0 in HS {let (r,rv,v,n)=stats(&b,&p,i-h0*12,i);write!(row,",{r:.17e},{rv:.17e},{v:.17e},{n}").unwrap();}
       let (r,rv,v,c)=stats(&b,&p,i,z);
       write!(row,",{r:.17e},{rv:.17e},{v:.17e},{c}").unwrap();
       writeln!(natural,"{row}").unwrap();n+=1;
       let j=((o-START)/3600-1) as usize;
       mt+=usize::from(!t[j].valid);mm+=usize::from(!m[j].valid);mi+=usize::from(!x[j].valid);
       if let Some((a,b,c,q,tr))=features(b[i-1],t[j],m[j],x[j]){
        writeln!(matched,"{row},{a:.17e},{b:.17e},{c:.17e},{q:.17e},{tr}").unwrap();k+=1;
       }
      }
     }o+=3600;
    }
    assert_eq!(n,expected[pi][hi],"{sym} {part} H{h}");
    let excluded=n-k;assert!(mt<=excluded&&mm<=excluded&&mi<=excluded&&excluded<=mt+mm+mi);
    writeln!(coverage,"{sym},{part},{h},{n},{k},{excluded},{mt},{mm},{mi}").unwrap();
    total+=n;total_match+=k;groups+=1;partition_counts[pi]+=n;
   }
  }
 }
 assert_eq!((spot_count,futures_count,intersection),(1051412,262488,87216));
 assert_eq!((total,groups,partition_counts),(322528,16,[252654,69874]));
 natural.flush().unwrap();matched.flush().unwrap();coverage.flush().unwrap();
 println!("PASS_C054_PANEL {total} {total_match} {groups} zero assessment");
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn current_origin_features_and_missing(){
  let s=Bar{close:2.,quote:0.,trades:0,valid:true};
  let t=Bar{close:4.,quote:12.,trades:9,valid:true};
  let m=Bar{close:8.,..t};let x=Bar{close:4.,..t};
  assert_eq!(features(s,t,m,x),Some((2_f64.ln(),2_f64.ln(),4_f64.ln(),12.,9)));
  for (a,b,c) in [(Bar::default(),m,x),(t,Bar::default(),x),(t,m,Bar::default())] {assert!(features(s,a,b,c).is_none());}
 }
 #[test]fn closed_bar_endpoint_and_gap(){
  let b=vec![Bar{close:1.,quote:2.,trades:3,valid:true},Bar{close:2.,quote:4.,trades:5,valid:true},Bar{close:4.,quote:8.,trades:9,valid:true}];
  let p=prefixes(&b);let (r,rv,v,n)=stats(&b,&p,1,3);
  assert!((r-4_f64.ln()).abs()<1e-14);assert!((rv-2.*2_f64.ln().powi(2)).abs()<1e-14);assert_eq!((v,n),(12.,14));
  let mut g=b;g[1].valid=false;let q=prefixes(&g);assert_eq!(q[3].missing-q[0].missing,1);
 }
}
