//! C052 paired point/directional forecasts; no development labels parsed.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const H:[usize;4]=[1,6,24,168];
const N:[[usize;4];2]=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
const TASK:[&str;3]=["BTCUSDT","ETHUSDT","spread"];
const REC:[&str;6]=["zero_half","mean_rate","calendar","ridge_own","ridge_joint","ridge_scaled_joint"];
const HEAD:[&str;2]=["point","direction"];
const P:[usize;3]=[8,20,28];
const EPS:f64=1e-12;
#[derive(Clone,Copy,Debug)]
struct Asset{r:[f64;4],v:[f64;4],y:Option<f64>}
#[derive(Clone,Copy,Debug)]
struct Joint{o:i64,a:[Asset;2]}
fn hour(o:i64)->usize{((o/3600)%24)as usize}
fn day(o:i64)->usize{((o/86400+3)%7)as usize}
fn bucket(o:i64)->usize{24*day(o)+hour(o)}
fn header()->String{
 let mut h=String::from("symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc");
 for j in H{for t in ["return","rv","quote","trades"]{h.push_str(&format!(",past_{t}_{j}"));}}
 h.push_str(",future_return,future_rv,future_quote,future_trades");h
}
fn parse_asset(x:&[&str],train:bool)->Asset{
 let r=std::array::from_fn(|j|x[6+4*j].parse::<f64>().unwrap());
 let v=std::array::from_fn(|j|x[7+4*j].parse::<f64>().unwrap());
 assert!(r.iter().all(|x|x.is_finite())&&v.iter().all(|x|x.is_finite()&&*x>=0.));
 let y=if train{let a=x[22].parse::<f64>().unwrap();assert!(a.is_finite());Some(a)}else{None};
 Asset{r,v,y}
}
fn load(path:&str)->[[Vec<Joint>;4];2]{
 let mut last=[[[None;4];2];2];
 let mut pairs:BTreeMap<(usize,usize,i64),[Option<Asset>;2]>=BTreeMap::new();
 for(i,line)in BufReader::new(File::open(path).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,header());continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
  let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
  let s=match x[0]{"BTCUSDT"=>0,"ETHUSDT"=>1,_=>panic!("symbol")};
  let h:usize=x[2].parse().unwrap();let k=H.iter().position(|&z|z==h).unwrap();
  let o:i64=x[3].parse().unwrap();let(lo,hi)=if p==0{(1578441600,1704067200)}else{(1704067200,1735689600)};
  assert!(o%3600==0&&o>=lo&&o+h as i64*3600<hi);
  assert_eq!(x[4].parse::<usize>().unwrap(),hour(o));assert_eq!(x[5].parse::<usize>().unwrap(),day(o));
  assert!(last[s][p][k].map_or(true,|z|o>z));last[s][p][k]=Some(o);
  let a=parse_asset(&x,p==0);
  assert!(pairs.entry((p,k,o)).or_default()[s].replace(a).is_none());
 }
 let mut out:[[Vec<Joint>;4];2]=std::array::from_fn(|_|std::array::from_fn(|_|Vec::new()));
 for((p,k,o),a)in pairs{out[p][k].push(Joint{o,a:a.map(|x|x.expect("unmatched asset key"))});}
 for p in 0..2{for k in 0..4{
  assert_eq!(out[p][k].len(),N[p][k]);
  if p==1{for(i,r)in out[p][k].iter().enumerate(){assert_eq!(r.o,1704067200+3600*i as i64);}}
 }}
 out
}
fn target(r:&Joint,t:usize)->f64{
 let a=r.a[0].y.expect("training label");let b=r.a[1].y.expect("training label");
 let y=match t{0=>a,1=>b,2=>a-b,_=>panic!("task")};assert!(y.is_finite());y
}
fn design(r:&Joint,t:usize)->[f64;28]{
 let [a,b]=r.a;let mut x=[0.;28];
 let h=std::f64::consts::TAU*hour(r.o)as f64/24.;
 let d=std::f64::consts::TAU*day(r.o)as f64/7.;
 x[4..8].copy_from_slice(&[h.sin(),h.cos(),d.sin(),d.cos()]);
 for j in 0..4{
  let (u,w,q,s)=match t{
   0=>(a.r[j],b.r[j],a.v[j],b.v[j]),
   1=>(b.r[j],a.r[j],b.v[j],a.v[j]),
   2=>(a.r[j]-b.r[j],(a.r[j]+b.r[j])/2.,a.v[j]+b.v[j],(a.v[j]+b.v[j])/4.),
   _=>panic!("task")};
  let q=q.max(EPS).sqrt();let s=s.max(EPS).sqrt();
  x[j]=u;x[8+j]=w;x[12+j]=(q*q).max(EPS).ln();x[16+j]=(s*s).max(EPS).ln();x[20+j]=u/q;x[24+j]=w/s;
 }
 assert!(x.iter().all(|v|v.is_finite()));x
}
struct Cal{global:[f64;2],calendar:[[f64;2];168],counts:[usize;168]}
fn calibrate(rows:&[Joint],y:&[[f64;2]])->Cal{
 assert_eq!(rows.len(),y.len());let n=y.len();assert!(n>0);
 let global=std::array::from_fn(|h|y.iter().map(|r|r[h]).sum::<f64>()/n as f64);
 let mut sums=[[0.;2];168];let mut counts=[0;168];
 for(r,v)in rows.iter().zip(y){let k=bucket(r.o);counts[k]+=1;for h in 0..2{sums[k][h]+=v[h];}}
 let calendar=std::array::from_fn(|k|std::array::from_fn(|h|(sums[k][h]+24.*global[h])/(counts[k]as f64+24.)));
 Cal{global,calendar,counts}
}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let p=b.len();
 for i in 0..p{
  let k=(i..p).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();
  a.swap(i,k);b.swap(i,k);let pivot=a[i][i];assert!(pivot.is_finite()&&pivot.abs()>1e-12);
  for j in i..p{a[i][j]/=pivot;}b[i]/=pivot;
  for k in 0..p{if k!=i{let f=a[k][i];for j in i..p{let t=a[i][j];a[k][j]-=f*t;}let t=b[i];b[k]-=f*t;}}
 }
 assert!(b.iter().all(|v|v.is_finite()));b
}
struct Fit{mean:Vec<f64>,sd:Vec<f64>,coef:Vec<f64>,ym:f64,res:f64}
impl Fit{
 fn predict(&self,x:&[f64])->f64{
  assert_eq!(x.len(),self.mean.len());
  let y=self.ym+x.iter().enumerate().map(|(i,v)|if self.sd[i]==0.{0.}else{(v-self.mean[i])/self.sd[i]*self.coef[i]}).sum::<f64>();
  assert!(y.is_finite());y
 }
}
fn fit(x:&[Vec<f64>],y:&[f64])->Fit{
 assert!(!x.is_empty()&&x.len()==y.len());let n=x.len()as f64;let p=x[0].len();
 assert!([8,20,28].contains(&p));assert!(x.iter().all(|r|r.len()==p&&r.iter().all(|v|v.is_finite()))&&y.iter().all(|v|v.is_finite()));
 let mean:Vec<f64>=(0..p).map(|j|x.iter().map(|r|r[j]).sum::<f64>()/n).collect();
 let sd:Vec<f64>=(0..p).map(|j|if x.iter().all(|r|r[j]==x[0][j]){0.}else{(x.iter().map(|r|(r[j]-mean[j]).powi(2)).sum::<f64>()/n).sqrt()}).collect();
 let ym=y.iter().sum::<f64>()/n;
 let mut a=vec![vec![0.;p];p];let mut b=vec![0.;p];
 for (r,t) in x.iter().zip(y){
  let z:Vec<f64>=(0..p).map(|j|if sd[j]==0.{0.}else{(r[j]-mean[j])/sd[j]}).collect();
  for i in 0..p{b[i]+=z[i]*(t-ym)/n;for j in 0..p{a[i][j]+=z[i]*z[j]/n;}}
 }
 for i in 0..p{a[i][i]+=0.1;}
 let coef=solve(a.clone(),b.clone());
 let res=(0..p).map(|i|((0..p).map(|j|a[i][j]*coef[j]).sum::<f64>()-b[i]).abs()).fold(0.,f64::max);
 assert!(res<=1e-8*(1.+b.iter().map(|v|v.abs()).fold(0.,f64::max)));
 Fit{mean,sd,coef,ym,res}
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),5,"panel forecasts calibration fits");
 let data=load(&args[1]);
 let mut out=BufWriter::new(File::create(&args[2]).unwrap());
 let mut cal=BufWriter::new(File::create(&args[3]).unwrap());
 let mut diag=BufWriter::new(File::create(&args[4]).unwrap());
 writeln!(out,"task,horizon_hours,origin_epoch,recipe,point,probability").unwrap();
 writeln!(cal,"task,horizon_hours,bucket,train_n,point,probability").unwrap();
 writeln!(diag,"task,horizon_hours,recipe,head,train_n,feature_index,mean,sd,coefficient,y_mean,normal_residual").unwrap();
 let(mut count,mut nc,mut nf,mut np)=(0,0,0,0);
 for(t,task)in TASK.into_iter().enumerate(){for(k,h)in H.into_iter().enumerate(){
  let tr=&data[0][k];let de=&data[1][k];let n=tr.len();
  let x:Vec<_>=tr.iter().map(|r|design(r,t)).collect();
  let y:Vec<_>=tr.iter().map(|r|{let v=target(r,t);[v,if v>0.{1.}else{0.}]}).collect();
  let c=calibrate(tr,&y);
  writeln!(cal,"{task},{h},-1,{n},{:.17e},{:.17e}",c.global[0],c.global[1]).unwrap();nc+=1;
  for b in 0..168{writeln!(cal,"{task},{h},{b},{},{:.17e},{:.17e}",c.counts[b],c.calendar[b][0],c.calendar[b][1]).unwrap();nc+=1;}
  let models:Vec<[Fit;2]>=P.into_iter().enumerate().map(|(j,p)|{
   let z:Vec<_>=x.iter().map(|r|r[..p].to_vec()).collect();
   std::array::from_fn(|head|{
    let values:Vec<_>=y.iter().map(|v|v[head]).collect();let f=fit(&z,&values);
    assert_eq!(f.ym,c.global[head]);
    for i in 0..p{writeln!(diag,"{task},{h},{},{},{n},{i},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",REC[j+3],HEAD[head],f.mean[i],f.sd[i],f.coef[i],f.ym,f.res).unwrap();np+=1;}
    nf+=1;f
   })
  }).collect();
  for r in de{
   assert!(r.a.iter().all(|a|a.y.is_none()));
   let z=design(r,t);
   let mut f=[[0.;2];6];f[0]=[0.,0.5];f[1]=c.global;f[2]=c.calendar[bucket(r.o)];
   for(j,m)in models.iter().enumerate(){f[j+3]=[m[0].predict(&z[..P[j]]),m[1].predict(&z[..P[j]]).clamp(0.,1.)];}
   for(j,v)in f.into_iter().enumerate(){
    assert!(v[0].is_finite()&&v[1].is_finite()&&(0. ..=1.).contains(&v[1]));
    writeln!(out,"{task},{h},{},{},{:.17e},{:.17e}",r.o,REC[j],v[0],v[1]).unwrap();count+=1;
   }
  }
 }}
 assert_eq!((count,nc,nf,np),(628866,2028,72,1344));
 out.flush().unwrap();cal.flush().unwrap();diag.flush().unwrap();
 println!("PASS_DIRECTION_PREDICT 12 72 72 628866 1257732 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 fn near(a:f64,b:f64){assert!((a-b).abs()<1e-10);}
 fn sample()->Joint{Joint{o:1704067200,a:[Asset{r:[2.;4],v:[4.;4],y:Some(2.)},Asset{r:[-1.;4],v:[5.;4],y:Some(-1.)}]}}
 #[test]fn spread_design(){let r=sample();let x=design(&r,2);assert_eq!(target(&r,2),3.);assert_eq!(&x[..4],&[3.;4]);assert_eq!(&x[8..12],&[0.5;4]);near(x[12],9_f64.ln());near(x[16],2.25_f64.ln());near(x[20],1.);near(x[24],1./3.);assert_eq!(bucket(r.o),0);}
 #[test]fn dev_label_ignored(){let mut v=vec!["0";26];v[22]="UNREADABLE";assert!(parse_asset(&v,false).y.is_none());}
 #[test]fn floors_and_calendar(){let mut r=sample();r.a[0].v=[0.;4];let x=design(&r,0);near(x[12],EPS.ln());near(x[20],2e6);let c=calibrate(&[r],&[[2.,1.]]);assert_eq!(c.global,[2.,1.]);assert_eq!(c.calendar[167],[2.,1.]);}
 #[test]fn ridge_constant(){let x=vec![vec![3.;28];4];let f=fit(&x,&[0.,1.,0.,1.]);assert_eq!(f.sd,vec![0.;28]);assert_eq!(f.coef,vec![0.;28]);near(f.predict(&x[0]),0.5);}
 #[test]fn ridge_nonconstant(){let mut x=vec![vec![0.;20];4];for(i,r)in x.iter_mut().enumerate(){r[0]=i as f64;}let f=fit(&x,&[0.,1.,2.,3.]);near(f.coef[0],1.25_f64.sqrt()/1.1);near(f.predict(&x[0]),1.5-1.5/1.1);}
}
