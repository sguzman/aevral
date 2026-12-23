use std::{collections::BTreeMap,env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::Path};
const SYMS:[&str;2]=["BTCUSDT","ETHUSDT"];
const HS:[i64;3]=[1,6,24];
const TS:[&str;3]=["rv","quote","trades"];
const REC:[&str;6]=["prior_reference","raw_ridge","dct_ridge","haar_ridge","raw_dct_ridge","raw_haar_ridge"];
const DEV:i64=1704067200;
const END:i64=1735689600;
const EPS:f64=1e-12;
#[derive(Clone)] struct Row {o:i64,y:[f64;3]}
type Key=(usize,usize,i64);
type RefKey=(usize,i64,usize,i64);
fn channel(a:[f64;4])->[f64;4] {assert!(a.iter().all(|v|v.is_finite()) && a[1..].iter().all(|v|*v>=0.));[a[0],a[1].max(EPS).ln(),a[2].ln_1p(),a[3].ln_1p()]}
fn read_panel(p:&str)->(BTreeMap<Key,[f64;4]>,BTreeMap<(usize,usize,i64),Vec<Row>>) {
 let mut hourly=BTreeMap::new();let mut rows:BTreeMap<_,Vec<Row>>=BTreeMap::new();
 for (i,l) in BufReader::new(File::open(p).unwrap()).lines().enumerate(){
  let l=l.unwrap();if i==0 {assert!(l.starts_with("symbol,partition,horizon_hours,origin_epoch,"));continue}
  let a:Vec<_>=l.split(',').collect();assert_eq!(a.len(),26);
  let s=SYMS.iter().position(|v|*v==a[0]).unwrap();let part=match a[1]{"train"=>0,"development"=>1,_=>panic!("partition")};
  let h:i64=a[2].parse().unwrap();let o:i64=a[3].parse().unwrap();
  assert!(o%3600==0 && if part==0 {o+h*3600<=DEV} else {o>=DEV && o+h*3600<=END});
  if h==1 {
   let tr:u64=a[9].parse().unwrap();
   let v=[a[6].parse().unwrap(),a[7].parse().unwrap(),a[8].parse().unwrap(),tr as f64];
   assert!(hourly.insert((s,part,o),channel(v)).is_none());
  }
  if HS.contains(&h) {
   let y=if part==0 {let tr:u64=a[25].parse().unwrap();[a[23].parse().unwrap(),a[24].parse().unwrap(),tr as f64]} else {
    assert!(a[22..26].iter().all(|x|*x=="0"));[0.;3]
   };
   rows.entry((s,part,h)).or_default().push(Row{o,y});
  }
 }
 (hourly,rows)
}
fn windows(s:usize,p:usize,h:i64,hour:&BTreeMap<Key,[f64;4]>,rows:&BTreeMap<(usize,usize,i64),Vec<Row>>)->Vec<(Row,[[f64;4];24])>{
 rows[&(s,p,h)].iter().filter_map(|r|{
  let mut w=[[0.;4];24];
  for (i,v) in w.iter_mut().enumerate(){*v=*hour.get(&(s,p,r.o-(23-i as i64)*3600))?;
   if !hour.contains_key(&(1-s,p,r.o-(23-i as i64)*3600)){return None}
  }Some((r.clone(),w))
 }).collect()
}
fn dct(x:&[f64;24])->[f64;24]{
 static BASIS:std::sync::OnceLock<[[f64;24];24]>=std::sync::OnceLock::new();
 let basis=BASIS.get_or_init(||std::array::from_fn(|k|std::array::from_fn(|i| {
  let a=if k==0 {1./24_f64.sqrt()} else {(2_f64/24.).sqrt()};
  (std::f64::consts::PI*(i as f64+0.5)*k as f64/24.).cos()*a
 })));
 std::array::from_fn(|k|x.iter().zip(&basis[k]).map(|(a,b)|a*b).sum())
}
fn haar(x:&[f64;24])->Vec<f64>{
 let mut v=Vec::new();for w in [2,4,8] {let mut sum=0.;let mut last=0.;
  for b in x.chunks_exact(w){let d=(b[..w/2].iter().sum::<f64>()-b[w/2..].iter().sum::<f64>())/(w as f64).sqrt();sum+=d*d;last=d;}
  v.push((sum/(24/w) as f64).ln_1p());v.push(last);
 }v
}
fn time(o:i64)->[f64;4]{
 let a=(o/3600%24) as f64*std::f64::consts::TAU/24.;
 let b=((o/86400+3)%7) as f64*std::f64::consts::TAU/7.;
 [a.sin(),a.cos(),b.sin(),b.cos()]
}
fn mean(v:&[f64])->f64 {
 let(mut s,mut c)=(0.,0.);for &x in v {let y=x-c;let t=s+y;c=(t-s)-y;s=t;}s/v.len() as f64
}
fn scales(v:&[f64])->(f64,f64){
 if v.iter().all(|x|*x==v[0]) {return(v[0],0.)}
 let m=mean(v);let d:Vec<_>=v.iter().map(|x|(x-m)*(x-m)).collect();(m,mean(&d).sqrt())
}
fn feature(w:&[[f64;4];24],o:i64,cs:&[(f64,f64);4],kind:usize)->Vec<f64>{
 let mut raw=Vec::new();let mut dc=Vec::new();let mut ha=Vec::new();
 for c in 0..4 {
  let mut x=[0.;24];for i in 0..24 {let(m,d)=cs[c];x[i]=if d==0.{0.}else{(w[i][c]-m)/d};}raw.extend(x);
  if kind==2 || kind==4 {let z=dct(&x);dc.extend_from_slice(&z[..4]);
   for (a,b) in [(4,8),(8,16),(16,24)] {dc.push((z[a..b].iter().map(|v|v*v).sum::<f64>()/(b-a) as f64).ln_1p())}}
  if kind==3 || kind==5 {ha.extend(haar(&x));}
 }
 let mut out=match kind {1=>raw,2=>dc,3=>ha,4=>{raw.extend(dc);raw},5=>{raw.extend(ha);raw},_=>panic!()};
 out.extend(time(o));out
}
fn fit(mut a:Vec<Vec<f64>>,mut b:Vec<[f64;3]>)->Vec<[f64;3]>{
 let n=b.len();for i in 0..n {let k=(i..n).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();
  a.swap(i,k);b.swap(i,k);let d=a[i][i];assert!(d.abs()>1e-14);
  for j in i..n {a[i][j]/=d}for t in 0..3 {b[i][t]/=d}
  for k in 0..n {if k==i {continue}let v=a[k][i];for j in i..n {let w=a[i][j];a[k][j]-=v*w}for t in 0..3 {let w=b[i][t];b[k][t]-=v*w}}
 }b
}
fn bucket(o:i64)->usize {((o/3600%24)+24*((o/86400+3)%7)) as usize}
fn transformed(y:f64,t:usize)->f64 {if t==0 {y.max(EPS).ln()}else{y.ln_1p()}}
fn inverse(z:f64,t:usize)->f64 {assert!(z.is_finite());let y=if t==0 {z.exp().max(EPS)} else {z.exp_m1().max(0.)};assert!(y.is_finite());y}
fn selected(s:usize,h:i64,t:usize,r:&str)->bool {
 if t==0 {r==if h==1 {"multiscale"}else{"ridge_l10"}}
 else {r==if h==24 && (s==0||t==1) {"seasonal_combined"}else{"seasonal_own"}}
}
fn refs(paths:[&str;2])->BTreeMap<RefKey,f64>{
 let mut m=BTreeMap::new();
 for (j,p) in paths.iter().enumerate() {
  for (i,l) in BufReader::new(File::open(p).unwrap()).lines().enumerate(){if i==0 {continue}let l=l.unwrap();let a:Vec<_>=l.split(',').collect();
   let s=SYMS.iter().position(|x|*x==a[0]).unwrap();let h:i64=a[1].parse().unwrap();
   if !HS.contains(&h){continue}let Some(t)=TS.iter().position(|x|*x==a[2]) else {continue};
   if (j==0)!=(t==0) || !selected(s,h,t,a[3]) {continue}
   assert!(m.insert((s,h,t,a[4].parse().unwrap()),a[5].parse().unwrap()).is_none());
  }
 }m
}
fn run(a:&[String]){
 let (hour,rows)=read_panel(&a[1]);let prior=refs([&a[2],&a[3]]);let out=Path::new(&a[4]);fs::create_dir_all(out).unwrap();
 let file=|n:&str|BufWriter::new(File::create(out.join(n)).unwrap());
 let(mut pred,mut coef,mut support)=(file("forecasts.csv"),file("coefficients.csv"),file("support.csv"));
 writeln!(pred,"symbol,horizon_hours,target,origin_epoch,recipe,transformed_prediction,prediction").unwrap();
 writeln!(coef,"symbol,horizon_hours,target,recipe,index,value").unwrap();
 writeln!(support,"symbol,horizon_hours,partition,natural,retained,dropped").unwrap();
 let mut count=0;
 for s in 0..2 {for h in HS {
  let train=windows(s,0,h,&hour,&rows);let dev=windows(s,1,h,&hour,&rows);
  for (p,w) in [(0,&train),(1,&dev)] {let n=rows[&(s,p,h)].len();writeln!(support,"{},{},{},{},{},{}",SYMS[s],h,if p==0 {"train"}else{"development"},n,w.len(),n-w.len()).unwrap();}
  let n=train.len();assert!(n>0 && !dev.is_empty());
  let mut cs=[(0.,0.);4];for c in 0..4 {let v:Vec<_>=train.iter().flat_map(|(_,w)|w.iter().map(|x|x[c])).collect();cs[c]=scales(&v);}
  let mut offset=[[0.;168];3];let mut y=vec![[0.;3];n];
  for t in 0..3 {
   let vals:Vec<_>=train.iter().map(|(r,_)|transformed(r.y[t],t)).collect();let g=mean(&vals);
   if t>0 {let mut sums=[0.;168];let mut ns=[0usize;168];for ((r,_),v) in train.iter().zip(&vals){let b=bucket(r.o);sums[b]+=v;ns[b]+=1}
    for b in 0..168 {offset[t][b]=(sums[b]+24.*g)/(ns[b] as f64+24.)}
   }
   for (i,(r,_)) in train.iter().enumerate(){y[i][t]=vals[i]-offset[t][bucket(r.o)]}
  }
  let mut predictions:Vec<Vec<[f64;3]>>=Vec::new();
  for kind in 1..=5 {
   let mut x:Vec<_>=train.iter().map(|(r,w)|feature(w,r.o,&cs,kind)).collect();
   let mut z:Vec<_>=dev.iter().map(|(r,w)|feature(w,r.o,&cs,kind)).collect();let p=x[0].len();
   assert_eq!(p,[0,100,32,28,128,124][kind]);
   let mut sc=vec![(0.,0.);p];for j in 0..p {let v:Vec<_>=x.iter().map(|r|r[j]).collect();sc[j]=scales(&v)}
   for row in x.iter_mut().chain(z.iter_mut()){for j in 0..p {let(m,d)=sc[j];row[j]=if d==0.{0.}else{(row[j]-m)/d}}}
   let dim=p+1;let mut g=vec![vec![0.;dim];dim];let mut rhs=vec![[0.;3];dim];
   for (r,yy) in x.iter().zip(&y) {for j in 0..dim {let u=if j==0 {1.}else{r[j-1]};
    for k in 0..=j {let v=if k==0 {1.}else{r[k-1]};g[j][k]+=u*v}
    for t in 0..3 {rhs[j][t]+=u*yy[t]}
   }}
   for j in 0..dim {for k in 0..=j {g[j][k]/=n as f64;g[k][j]=g[j][k]}if j>0 {g[j][j]+=0.1}for t in 0..3 {rhs[j][t]/=n as f64}}
   let b=fit(g,rhs);
   for t in 0..3 {for (j,v) in b.iter().enumerate(){writeln!(coef,"{},{},{},{},{},{:.17e}",SYMS[s],h,TS[t],REC[kind],j,v[t]).unwrap()}}
   let mut pp=Vec::with_capacity(z.len());for r in z {let mut a=b[0];for (j,v) in r.iter().enumerate(){for t in 0..3 {a[t]+=v*b[j+1][t]}}pp.push(a)}predictions.push(pp);
  }
  for t in 0..3 {for (i,(r,_)) in dev.iter().enumerate() {
   let v=prior[&(s,h,t,r.o)];writeln!(pred,"{},{},{},{},{},,{:.17e}",SYMS[s],h,TS[t],r.o,REC[0],v).unwrap();count+=1;
   for k in 1..=5 {let z=predictions[k-1][i][t]+offset[t][bucket(r.o)];let v=inverse(z,t);
    writeln!(pred,"{},{},{},{},{},{:.17e},{:.17e}",SYMS[s],h,TS[t],r.o,REC[k],z,v).unwrap();count+=1;
   }
  }}
 }}
 pred.flush().unwrap();coef.flush().unwrap();support.flush().unwrap();
 println!("PASS_C056_FORECAST 90 {count} zero assessment");
}
fn selftest(){
 let x=std::array::from_fn(|i|i as f64/24.);let z=dct(&x);
 assert!((x.iter().map(|v|v*v).sum::<f64>()-z.iter().map(|v|v*v).sum::<f64>()).abs()<1e-12);
 let h=haar(&x);assert_eq!(h.len(),6);assert!((h[1]+(1_f64/24.)/2_f64.sqrt()).abs()<1e-12);
 assert_eq!(scales(&[2.,2.,2.]),(2.,0.));
 let g=vec![vec![2.,0.],vec![0.,4.]];assert_eq!(fit(g,vec![[2.;3],[4.;3]]),vec![[1.;3],[1.;3]]);
 let mut hour=BTreeMap::new();for s in 0..2 {for i in 0..24 {hour.insert((s,0,i*3600),[0.;4]);}}
 let mut rows=BTreeMap::new();rows.insert((0,0,1),vec![Row{o:23*3600,y:[0.;3]}]);
 let before=windows(0,0,1,&hour,&rows);assert_eq!(before.len(),1);hour.insert((0,0,24*3600),[99.;4]);assert_eq!(before[0].1,windows(0,0,1,&hour,&rows)[0].1);hour.remove(&(1,0,3600));assert!(windows(0,0,1,&hour,&rows).is_empty());
 println!("PASS_C056_RUST_SYNTHETIC");
}
fn main(){let a:Vec<_>=env::args().collect();if a.get(1).map(String::as_str)==Some("--selftest"){selftest()}else{assert_eq!(a.len(),5);run(&a)}}
#[cfg(test)]mod tests{#[test]fn synthetic(){super::selftest()}}
