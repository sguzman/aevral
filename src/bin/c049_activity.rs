//! C049 frozen market activity tournament, train-only fits.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const HS:[usize;4]=[1,6,24,168];
const SYMS:[&str;2]=["BTCUSDT","ETHUSDT"];
const TS:[&str;2]=["quote","trades"];
const REC:[&str;8]=["persistence","champion","seasonal_own","joint_activity","own_volatility","cross_activity","combined","seasonal_combined"];
#[derive(Clone)]
struct Row{o:i64,bucket:usize,past:[[f64;4];4],y:[f64;2]}
fn sym(s:&str)->usize{SYMS.iter().position(|&x|x==s).unwrap()}
fn features(a:&Row,b:&Row,t:usize,j:usize)->Vec<f64>{
 assert_eq!(a.o,b.o);assert_eq!(a.bucket,b.bucket);
 let hour=std::f64::consts::TAU*(a.bucket%24)as f64/24.;
 let day=std::f64::consts::TAU*(a.bucket/24)as f64/7.;
 let mut x:Vec<_>=a.past.iter().map(|v|v[t+2].ln_1p()).collect();
 x.extend([hour.sin(),hour.cos(),day.sin(),day.cos()]);
 if [1,4,5].contains(&j){x.extend(a.past.iter().map(|v|v[3-t].ln_1p()));}
 if [2,4,5].contains(&j){for v in a.past{x.extend([v[0],v[1].max(1e-12).ln()]);}}
 if [3,4,5].contains(&j){for v in b.past{x.extend([v[2].ln_1p(),v[3].ln_1p()]);}}
 assert_eq!(x.len(),[8,12,16,16,28,28][j]);assert!(x.iter().all(|v|v.is_finite()));x
}
struct Fit{mean:Vec<f64>,sd:Vec<f64>,ym:f64,beta:Vec<f64>,res:f64}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let n=b.len();for i in 0..n{let k=(i..n).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();a.swap(i,k);b.swap(i,k);
 let v=a[i][i];assert!(v.is_finite()&&v.abs()>1e-12);
 for j in i..n{a[i][j]/=v;}b[i]/=v;
 for k in 0..n{if k!=i{let v=a[k][i];for j in i..n{a[k][j]-=v*a[i][j];}b[k]-=v*b[i];}}}assert!(b.iter().all(|v|v.is_finite()));b
}
fn fit(rows:&[(Vec<f64>,f64)],pen:f64)->Fit{
 let d=rows[0].0.len();let n=rows.len()as f64;let mut mean=vec![0.;d];let mut ym=0.;
 for (x,y) in rows{for j in 0..d{mean[j]+=x[j]/n;}ym+=*y/n;}
 let mut sd=vec![0.;d];for (x,_) in rows{for j in 0..d{sd[j]+=(x[j]-mean[j]).powi(2)/n;}}
 for j in 0..d{sd[j]=if rows.iter().all(|r|r.0[j]==rows[0].0[j]){0.}else{sd[j].sqrt()};}
 let mut a=vec![vec![0.;d];d];let mut b=vec![0.;d];let mut z=vec![0.;d];
 for (x,y) in rows{for j in 0..d{z[j]=if sd[j]==0.{0.}else{(x[j]-mean[j])/sd[j]};}
 let y=*y-ym;for i in 0..d{b[i]+=z[i]*y/n;for j in 0..d{a[i][j]+=z[i]*z[j]/n;}}}
 for i in 0..d{a[i][i]+=pen;}
 let beta=solve(a.clone(),b.clone());
 let res=(0..d).map(|i|((0..d).map(|j|a[i][j]*beta[j]).sum::<f64>()-b[i]).abs()).fold(0.,f64::max);
 assert!(res<=1e-8*(1.+b.iter().map(|v|v.abs()).fold(0.,f64::max)));
 Fit{mean,sd,ym,beta,res}
}

fn predict(f:&Fit,x:&[f64],offset:f64)->f64{
 let z=offset+f.ym+(0..x.len()).map(|j|if f.sd[j]==0.{0.}else{(x[j]-f.mean[j])/f.sd[j]*f.beta[j]}).sum::<f64>();
 let y=z.exp_m1();assert!(y.is_finite());y.max(0.)
}
fn seasonal(rows:&[Row],t:usize)->[f64;168]{
 let mu=rows.iter().map(|r|r.y[t].ln_1p()).sum::<f64>()/rows.len()as f64;
 let mut sum=[0.;168];let mut n=[0usize;168];
 for r in rows{sum[r.bucket]+=r.y[t].ln_1p();n[r.bucket]+=1;}
 std::array::from_fn(|j|(sum[j]+24.*mu)/(n[j]as f64+24.))
}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),5);
 let mut groups:BTreeMap<(usize,usize,usize),Vec<Row>>=BTreeMap::new();
 for (i,line) in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){
 let l=line.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
 let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
 let s=sym(x[0]);let h:usize=x[2].parse().unwrap();assert!(HS.contains(&h));let o:i64=x[3].parse().unwrap();assert_eq!(o%3600,0);
 assert!(o>=if p==0{1578441600}else{1704067200});assert!(o+h as i64*3600<if p==0{1704067200}else{1735689600});
 let hour:usize=x[4].parse().unwrap();let day:usize=x[5].parse().unwrap();assert_eq!(hour,((o/3600)%24)as usize);assert_eq!(day,((o/86400+3)%7)as usize);
 let past=std::array::from_fn(|i|std::array::from_fn(|j|x[6+4*i+j].parse::<f64>().unwrap()));
 let y=std::array::from_fn(|j|x[24+j].parse::<f64>().unwrap());
 assert!(past.iter().all(|v|v.iter().enumerate().all(|(j,v)|v.is_finite()&&(j==0||*v>=0.)))&&y.iter().all(|v|v.is_finite()&&*v>=0.));
 let g=groups.entry((s,h,p)).or_default();assert!(g.last().map_or(true,|r|o>r.o));g.push(Row{o,bucket:day*24+hour,past,y});
 }assert_eq!(groups.len(),16);
 let mut controls:BTreeMap<(usize,usize,usize,i64,usize),f64>=BTreeMap::new();
 for(i,l)in BufReader::new(File::open(&a[2]).unwrap()).lines().enumerate(){let l=l.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),6);
 let t=match x[2]{"quote"=>0,"trades"=>1,_=>continue};let s=sym(x[0]);let h:usize=x[1].parse().unwrap();
 let champion=if s==1&&h==6&&t==0{"ridge_l10"}else{"ridge_l1"};
 let j=if x[3]=="reference"{0}else if x[3]==champion{1}else{continue};
 let o:i64=x[4].parse().unwrap();let v:f64=x[5].parse().unwrap();assert!(v.is_finite()&&v>=0.);assert!(controls.insert((s,h,t,o,j),v).is_none());
 }assert_eq!(controls.len(),279496);
 let mut out=BufWriter::new(File::create(&a[3]).unwrap());let mut diag=BufWriter::new(File::create(&a[4]).unwrap());
 writeln!(out,"symbol,horizon_hours,target,recipe,origin_epoch,prediction").unwrap();
 writeln!(diag,"symbol,horizon_hours,target,recipe,train_n,dev_n,dimension,normal_residual").unwrap();
 let mut total=0;
 for s in 0..2{for(k,h)in HS.into_iter().enumerate(){
 let tr=&groups[&(s,h,0)];let de=&groups[&(s,h,1)];let otr=&groups[&(1-s,h,0)];let ode=&groups[&(1-s,h,1)];
 assert_eq!(tr.len(),[32289,32214,31944,29880][k]);assert_eq!(de.len(),[8783,8778,8760,8616][k]);
 for(a,b)in [(tr,otr),(de,ode)]{assert_eq!(a.len(),b.len());assert!(a.iter().zip(b).all(|(x,y)|x.o==y.o&&x.bucket==y.bucket));}
 for t in 0..2{
 let pen=if s==1&&h==6&&t==0{0.1}else{0.01};
 let season=seasonal(tr,t);let fits:Vec<_>=(0..6).map(|j|{
 let data:Vec<_>=tr.iter().zip(otr).map(|(a,b)|(features(a,b,t,j),a.y[t].ln_1p()-if j==0||j==5{season[a.bucket]}else{0.})).collect();
 let f=fit(&data,pen);writeln!(diag,"{},{h},{},{},{},{},{},{:.17e}",SYMS[s],TS[t],REC[j+2],tr.len(),de.len(),f.beta.len(),f.res).unwrap();f
 }).collect();
 for(a,b)in de.iter().zip(ode){
 let mut p=[0.;8];for j in 0..2{p[j]=controls.remove(&(s,h,t,a.o,j)).unwrap();}
 for j in 0..6{p[j+2]=predict(&fits[j],&features(a,b,t,j),if j==0||j==5{season[a.bucket]}else{0.});}
 for j in 0..8{writeln!(out,"{},{h},{},{},{},{:.17e}",SYMS[s],TS[t],REC[j],a.o,p[j]).unwrap();total+=1;}
 }
 }
 }}
 assert!(controls.is_empty());assert_eq!(total,1117984);out.flush().unwrap();diag.flush().unwrap();println!("PASS_ACTIVITY_PREDICT 16 128 96 1117984 zero assessment");
}
#[cfg(test)]mod tests{use super::*;#[test]fn constant_target(){let d=vec![(vec![1.,2.],3.),(vec![1.,3.],3.)];let f=fit(&d,0.01);assert!((predict(&f,&[1.,4.],0.)-3_f64.exp_m1()).abs()<1e-12);}#[test]fn seasonal_constant(){let r=Row{o:0,bucket:0,past:[[0.;4];4],y:[10.,20.]};let s=seasonal(&[r],0);assert!(s.iter().all(|v|(*v-10_f64.ln_1p()).abs()<1e-12));}}
