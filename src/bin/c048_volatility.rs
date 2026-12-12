//! C048 frozen volatility model tournament.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const HS:[usize;4]=[1,6,24,168];
const SYMS:[&str;2]=["BTCUSDT","ETHUSDT"];
const REC:[&str;9]=["persistence","champion","ewma_short","ewma_long","garch_fast","garch_persistent","ridge_own","ridge_cross","ridge_combined"];
type Key=(usize,usize,i64);
#[derive(Clone)]
struct Features{past:[f64;16],state:Option<[f64;4]>}
fn sym(s:&str)->usize{SYMS.iter().position(|&x|x==s).unwrap()}
fn logrv(v:f64)->f64{assert!(v.is_finite()&&v>=0.);v.max(1e-12).ln()}
fn xvec(own:&Features,other:&Features,o:i64,recipe:usize)->Vec<f64>{
 let a=std::f64::consts::TAU*((o/3600)%24)as f64/24.;
 let b=std::f64::consts::TAU*((o/86400+3)%7)as f64/7.;
 let mut x:Vec<f64>=(0..4).map(|k|logrv(own.past[4*k+1])).collect();
 x.extend([a.sin(),a.cos(),b.sin(),b.cos()]);
 if recipe!=1{for k in 0..4{x.extend([own.past[4*k],logrv(own.past[4*k+2]),logrv(own.past[4*k+3])]);}}
 if recipe!=0{for k in 0..4{x.push(logrv(other.past[4*k+1]));}}
 assert_eq!(x.len(),[20,12,24][recipe]);x
}
struct Fit{mean:Vec<f64>,sd:Vec<f64>,ym:f64,beta:Vec<f64>,res:f64}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let n=b.len();for i in 0..n{let k=(i..n).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();a.swap(i,k);b.swap(i,k);
 let v=a[i][i];assert!(v.is_finite()&&v.abs()>1e-12);
 for j in i..n{a[i][j]/=v;}b[i]/=v;
 for k in 0..n{if k!=i{let v=a[k][i];for j in i..n{a[k][j]-=v*a[i][j];}b[k]-=v*b[i];}}}assert!(b.iter().all(|v|v.is_finite()));b
}
fn fit(rows:&[(Vec<f64>,f64)])->Fit{
 let d=rows[0].0.len();let n=rows.len()as f64;let mut mean=vec![0.;d];let mut ym=0.;
 for (x,y) in rows{for j in 0..d{mean[j]+=x[j]/n;}ym+=logrv(*y)/n;}
 let mut sd=vec![0.;d];for (x,_) in rows{for j in 0..d{sd[j]+=(x[j]-mean[j]).powi(2)/n;}}
 for j in 0..d{sd[j]=if rows.iter().all(|r|r.0[j]==rows[0].0[j]){0.}else{sd[j].sqrt()};}
 let mut a=vec![vec![0.;d];d];let mut b=vec![0.;d];let mut z=vec![0.;d];
 for (x,y) in rows{for j in 0..d{z[j]=if sd[j]==0.{0.}else{(x[j]-mean[j])/sd[j]};}
 let y=logrv(*y)-ym;for i in 0..d{b[i]+=z[i]*y/n;for j in 0..d{a[i][j]+=z[i]*z[j]/n;}}}
 for i in 0..d{a[i][i]+=0.1;}
 let beta=solve(a.clone(),b.clone());
 let res=(0..d).map(|i|((0..d).map(|j|a[i][j]*beta[j]).sum::<f64>()-b[i]).abs()).fold(0.,f64::max);
 assert!(res<=1e-8*(1.+b.iter().map(|v|v.abs()).fold(0.,f64::max)));
 Fit{mean,sd,ym,beta,res}
}
fn predict(f:&Fit,x:&[f64])->f64{
 let y=f.ym+(0..x.len()).map(|j|if f.sd[j]==0.{0.}else{(x[j]-f.mean[j])/f.sd[j]*f.beta[j]}).sum::<f64>();positive(y.exp())
}
fn positive(v:f64)->f64{assert!(v.is_finite()&&v>=0.);v.max(1e-12)}
fn garch(v:f64,m:f64,p:f64,n:usize)->f64{
 // Finite geometric mean-reversion sum; independent audit uses explicit recursion.
 let g=(1.-p.powi(n as i32))/(1.-p);
 positive(n as f64*m+(v-m)*g)
}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),7);
 let mut features:BTreeMap<Key,Features>=BTreeMap::new();
 for (i,line) in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){
 let l=line.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),23);
 let s=sym(x[0]);let p=match x[1]{"train"=>0,"development"=>1,_=>panic!("partition")};let o:i64=x[2].parse().unwrap();
 let past=std::array::from_fn(|j|x[3+j].parse::<f64>().unwrap());assert!(past.iter().enumerate().all(|(j,v)|v.is_finite()&&(j%4==0||*v>=0.)));
 let state=if p==0{assert!(x[19..].iter().all(|v|v.is_empty()));None}else{Some(std::array::from_fn(|j|x[19+j].parse::<f64>().unwrap()))};
 assert!(features.insert((s,p,o),Features{past,state}).is_none());
 }assert_eq!(features.len(),82144);
 let mut cal=[None;2];for(i,l)in BufReader::new(File::open(&a[2]).unwrap()).lines().enumerate(){let l=l.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),3);let s=sym(x[0]);let n:usize=x[1].parse().unwrap();let m:f64=x[2].parse().unwrap();assert!(n>0&&m.is_finite()&&m>0.&&cal[s].is_none());cal[s]=Some(m);}
 let mut groups:BTreeMap<(usize,usize),[Vec<(i64,f64)>;2]>=BTreeMap::new();
 for(i,l)in BufReader::new(File::open(&a[3]).unwrap()).lines().enumerate(){let l=l.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
 let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
 let s=sym(x[0]);let h:usize=x[2].parse().unwrap();assert!(HS.contains(&h));let o:i64=x[3].parse().unwrap();assert!(o>=if p==0{1578441600}else{1704067200});assert!(o+h as i64*3600<if p==0{1704067200}else{1735689600});
 let y:f64=x[23].parse().unwrap();assert!(y.is_finite()&&y>=0.);
 let own=&features[&(s,p,o)];assert!(features.contains_key(&(1-s,p,o)));
 for j in 0..4{let old:f64=x[7+4*j].parse().unwrap();assert!((old-own.past[4*j+1]).abs()<=1e-10+1e-8*old.abs());}
 let rows=&mut groups.entry((s,h)).or_default()[p];assert!(rows.last().map_or(true,|v|o>v.0));rows.push((o,y));
 }assert_eq!(groups.len(),8);
 let mut controls:BTreeMap<(usize,usize,i64,usize),f64>=BTreeMap::new();
 for(i,l)in BufReader::new(File::open(&a[4]).unwrap()).lines().enumerate(){let l=l.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),6);if x[2]!="rv"{continue}
 let s=sym(x[0]);let h:usize=x[1].parse().unwrap();let k=if x[3]=="reference"{0}else if x[3]==if h==1{"multiscale"}else{"ridge_l10"}{1}else{continue};
 let o:i64=x[4].parse().unwrap();let v:f64=x[5].parse().unwrap();assert!(v.is_finite()&&v>=1e-12);assert!(controls.insert((s,h,o,k),v).is_none());
 }assert_eq!(controls.len(),139748);
 let mut out=BufWriter::new(File::create(&a[5]).unwrap());let mut diag=BufWriter::new(File::create(&a[6]).unwrap());
 writeln!(out,"symbol,horizon_hours,recipe,origin_epoch,prediction").unwrap();
 writeln!(diag,"symbol,horizon_hours,recipe,train_n,dev_n,dimension,normal_residual").unwrap();
 let mut total=0;for((s,h),rows)in groups{let k=HS.iter().position(|&x|x==h).unwrap();assert_eq!(rows[0].len(),[32289,32214,31944,29880][k]);assert_eq!(rows[1].len(),[8783,8778,8760,8616][k]);
 let fits:Vec<_>=(0..3).map(|j|{let data:Vec<_>=rows[0].iter().map(|&(o,y)|(xvec(&features[&(s,0,o)],&features[&(1-s,0,o)],o,j),y)).collect();let f=fit(&data);
 writeln!(diag,"{},{h},{},{},{},{},{:.17e}",SYMS[s],REC[6+j],rows[0].len(),rows[1].len(),f.beta.len(),f.res).unwrap();f}).collect();
 for (o,_)in rows[1].iter().copied(){let own=&features[&(s,1,o)];let other=&features[&(1-s,1,o)];let v=own.state.unwrap();let m=cal[s].unwrap();let n=h*12;
 let mut p=[0.;9];for j in 0..2{p[j]=controls.remove(&(s,h,o,j)).unwrap();}
 p[2]=positive(v[0]*n as f64);p[3]=positive(v[1]*n as f64);p[4]=garch(v[2],m,0.10+0.85,n);p[5]=garch(v[3],m,0.05+0.94,n);
 for j in 0..3{p[6+j]=predict(&fits[j],&xvec(own,other,o,j));}
 for j in 0..9{writeln!(out,"{},{h},{},{o},{:.17e}",SYMS[s],REC[j],p[j]).unwrap();total+=1;}
 }
 }assert!(controls.is_empty());assert_eq!(total,628866);out.flush().unwrap();diag.flush().unwrap();println!("PASS_VOL_PREDICT 8 72 24 628866 zero assessment");
}
#[cfg(test)]mod tests{use super::*;#[test]fn geometric(){let m=0.01;let v=0.03;let p=0.95;let mut x=v;let mut sum=0.;for _ in 0..72{sum+=x;x=(1.-p)*m+p*x;}assert!((garch(v,m,p,72)-sum).abs()<1e-12);}#[test]fn identity(){assert_eq!(solve(vec![vec![2.,0.],vec![0.,2.]],vec![4.,6.]),vec![2.,3.]);}}
