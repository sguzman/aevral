//! C051 frozen covariance forecasts, train-only fits, development-only outputs.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const H:[usize;4]=[1,6,24,168];
const N:[[usize;4];2]=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
const TRAIN:i64=1578441600;
const DEV:i64=1704067200;
const END:i64=1735689600;
const EPS:f64=1e-12;
const REC:[&str;10]=["static_cov","persistence_cov","multiscale_cov","static_corr_strong","persistence_corr_strong","multiscale_corr_strong","shrink_corr_strong","factor_multiscale","ridge_corr_strong","ridge_lag_corr_strong"];
type Mat=[f64;3];
type Features=[[f64;4];4];
fn part(x:&str)->usize{match x{"train"=>0,"development"=>1,_=>panic!("unexpected partition")}}
fn hor(x:&str)->usize{let h:usize=x.parse().unwrap();H.iter().position(|&v|v==h).unwrap()}
fn origin(x:&str,p:usize,k:usize)->i64{
 let o:i64=x.parse().unwrap();assert!(o%3600==0);
 let (lo,hi)=if p==0{(TRAIN,DEV)}else{(DEV,END)};
 assert!(o>=lo&&o+H[k]as i64*3600<hi);o
}
fn observed(m:Mat)->Mat{
 let [a,b,c]=m;assert!(m.iter().all(|v|v.is_finite())&&a>=0.&&b>=0.);
 let d=(a*b).sqrt();assert!(c.abs()<=d+1e-10+1e-8*d);m
}
fn rho([a,b,c]:Mat)->f64{if a>0.&&b>0.{(c/(a*b).sqrt()).clamp(-1.,1.)}else{0.}}
fn g(r:f64)->f64{r.clamp(-0.99,0.99)}
fn mat(x:[f64;4])->Mat{[x[0],x[1],x[2]]}
fn regularize(mut m:Mat)->Mat{
 m[0]+=EPS;m[1]+=EPS;
 assert!(m.iter().all(|v|v.is_finite())&&m[0]>0.&&m[1]>0.&&m[0]*m[1]-m[2]*m[2]>0.,"non-SPD forecast");m
}
fn jmat(v:[f64;2],r:f64)->Mat{
 assert!(r.is_finite()&&r.abs()<=0.99&&v.iter().all(|v|v.is_finite()&&*v>=EPS));
 [v[0],v[1],r*(v[0]*v[1]).sqrt()]
}
fn multiscale(f:&Features,h:usize)->Mat{
 let w=[0.5,0.25,0.15,0.10];
 std::array::from_fn(|k|(0..4).map(|i|w[i]*(h as f64/H[i]as f64)*f[i][k]).sum())
}
fn factor(m:Mat,beta:f64)->Mat{
 let [a,b,c]=m;let t=2.*beta*c;let v=beta*beta*a;let e=b-t+v;
 assert!(e>=-1e-12-1e-10*(b.abs()+t.abs()+v.abs()),"negative residual variance");
 [a,v+e.max(0.),beta*a]
}
fn design(o:i64,f:&Features,lag:bool)->Vec<f64>{
 let mut x:Vec<f64>=f.iter().map(|&v|g(rho(mat(v))).atanh()).collect();
 let a=std::f64::consts::TAU*((o/3600)%24)as f64/24.;
 let b=std::f64::consts::TAU*((o/86400+3)%7)as f64/7.;
 x.extend([a.sin(),a.cos(),b.sin(),b.cos()]);
 if lag{x.extend(f.iter().map(|v|v[3]));}x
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
  assert!(y.is_finite());g(y.tanh())
 }
}
fn fit(x:&[Vec<f64>],y:&[f64])->Fit{
 assert!(!x.is_empty()&&x.len()==y.len());let n=x.len()as f64;let p=x[0].len();
 assert!(p==8||p==12);assert!(x.iter().all(|r|r.len()==p&&r.iter().all(|v|v.is_finite()))&&y.iter().all(|v|v.is_finite()));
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
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),7,"features targets C047 forecasts calibration fits");
 let mut features:BTreeMap<(usize,i64),Features>=BTreeMap::new();
 let mut header=String::from("partition,origin_epoch");for h in H{for v in ["a","b","c","d"]{header.push_str(&format!(",past_{v}_{h}"));}}
 let mut last=None;
 for(i,line)in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,header);continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),18);
  let p=part(x[0]);let o=origin(x[1],p,0);let key=(p,o);assert!(last.map_or(true,|v|key>v));last=Some(key);
  let f:Features=std::array::from_fn(|j|std::array::from_fn(|k|x[2+4*j+k].parse().unwrap()));
  for v in f{observed(mat(v));assert!(v[3].is_finite()&&v[3].abs()<=2.);}
  assert!(features.insert(key,f).is_none());
 }
 for p in 0..2{assert_eq!(features.range((p,i64::MIN)..=(p,i64::MAX)).count(),N[p][0]);}
 let mut train:[Vec<(i64,Mat)>;4]=std::array::from_fn(|_|Vec::new());
 let mut dev:[Vec<i64>;4]=std::array::from_fn(|_|Vec::new());
 let mut last_target=None;
 for(i,line)in BufReader::new(File::open(&a[2]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,"partition,horizon_hours,origin_epoch,future_a,future_b,future_c");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),6);
  let p=part(x[0]);let k=hor(x[1]);let o=origin(x[2],p,k);
  assert!(features.contains_key(&(p,o)));let key=(p,k,o);
  // Ordering is partition, horizon, then origin; separate key type from feature scan.
  if p==0{let s=observed([x[3].parse().unwrap(),x[4].parse().unwrap(),x[5].parse().unwrap()]);
   assert!(train[k].last().map_or(true,|v|v.0<o));train[k].push((o,s));
  }else{assert!(dev[k].last().map_or(true,|&v|v<o));dev[k].push(o);}
  assert!(last_target.map_or(true,|v|key>v));last_target=Some(key);
 }
 for k in 0..4{assert_eq!(train[k].len(),N[0][k]);assert_eq!(dev[k].len(),N[1][k]);}
 for (&(p,o),_) in &features{assert!(if p==0{train[0].binary_search_by_key(&o,|v|v.0).is_ok()}else{dev[0].binary_search(&o).is_ok()});}
 let mut marginal:BTreeMap<(usize,usize,i64),f64>=BTreeMap::new();
 for(i,line)in BufReader::new(File::open(&a[3]).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,"symbol,horizon_hours,target,recipe,origin_epoch,prediction");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),6);if x[2]!="rv"{continue}
  let k=hor(x[1]);if x[3]!=if k==0{"multiscale"}else{"ridge_l10"}{continue}
  let s=match x[0]{"BTCUSDT"=>0,"ETHUSDT"=>1,_=>panic!("symbol")};
  let o=origin(x[4],1,k);assert!(dev[k].binary_search(&o).is_ok());
  let v:f64=x[5].parse().unwrap();assert!(v.is_finite()&&v>=EPS);
  assert!(marginal.insert((s,k,o),v).is_none());
 }
 assert_eq!(marginal.len(),69874);
 let mut out=BufWriter::new(File::create(&a[4]).unwrap());
 let mut cal=BufWriter::new(File::create(&a[5]).unwrap());
 let mut fits=BufWriter::new(File::create(&a[6]).unwrap());
 writeln!(out,"horizon_hours,origin_epoch,recipe,a,b,c").unwrap();
 writeln!(cal,"horizon_hours,train_n,k_a,k_b,k_c,g,beta").unwrap();
 writeln!(fits,"horizon_hours,recipe,train_n,feature_index,mean,sd,coefficient,y_mean,normal_residual").unwrap();
 let(mut total,mut nfit,mut ncoef)=(0,0,0);
 for(k,h)in H.into_iter().enumerate(){
  let n=train[k].len();let km:Mat=observed(std::array::from_fn(|j|train[k].iter().map(|r|r.1[j]).sum::<f64>()/n as f64));
  let gh=g(rho(km));let beta=km[2]/km[0].max(EPS);
  assert!(beta.is_finite());
  writeln!(cal,"{h},{n},{:.17e},{:.17e},{:.17e},{gh:.17e},{beta:.17e}",km[0],km[1],km[2]).unwrap();
  let y:Vec<f64>=train[k].iter().map(|r|g(rho(r.1)).atanh()).collect();
  let models:[Fit;2]=std::array::from_fn(|j|{
   let x:Vec<_>=train[k].iter().map(|r|design(r.0,&features[&(0,r.0)],j==1)).collect();
   fit(&x,&y)
  });
  for(j,f)in models.iter().enumerate(){
   for i in 0..f.coef.len(){
    writeln!(fits,"{h},{},{n},{i},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",REC[8+j],f.mean[i],f.sd[i],f.coef[i],f.ym,f.res).unwrap();ncoef+=1;
   }nfit+=1;
  }
  for &o in &dev[k]{
   let f=&features[&(1,o)];let t=mat(f[k]);let m=multiscale(f,h);
   let v=[marginal.remove(&(0,k,o)).unwrap(),marginal.remove(&(1,k,o)).unwrap()];
   let gt=g(rho(t));let gm=g(rho(m));
   let all=[km,t,m,jmat(v,gh),jmat(v,gt),jmat(v,gm),jmat(v,(gh+gm)/2.),factor(m,beta),jmat(v,models[0].predict(&design(o,f,false))),jmat(v,models[1].predict(&design(o,f,true)))].map(regularize);
   for j in [4,5,6,8,9]{assert_eq!(all[j][..2],all[3][..2]);}
   for(j,q)in all.into_iter().enumerate(){writeln!(out,"{h},{o},{},{:.17e},{:.17e},{:.17e}",REC[j],q[0],q[1],q[2]).unwrap();total+=1;}
  }
 }
 assert!(marginal.is_empty());assert_eq!(total,349370);assert_eq!(nfit,8);assert_eq!(ncoef,80);
 out.flush().unwrap();cal.flush().unwrap();fits.flush().unwrap();
 println!("PASS_COV_PREDICT 4 40 8 349370 1048110 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 fn near(a:f64,b:f64){assert!((a-b).abs()<1e-10);}
 #[test]fn matrix_and_factor(){let m=[4.,9.,3.];near(rho(m),0.5);let q=factor(m,0.75);near(q[0],4.);near(q[1],9.);near(q[2],3.);assert_eq!(regularize([0.,0.,0.]),[EPS,EPS,0.]);}
 #[test]fn weighted_and_margins(){let f=[[1.,4.,2.,0.];4];let v=multiscale(&f,1);let w=0.5+0.25/6.+0.15/24.+0.10/168.;near(v[0],w);near(v[2],2.*w);let a=regularize(jmat([2.,8.],-0.9));let b=regularize(jmat([2.,8.],0.9));assert_eq!(a[..2],b[..2]);}
 #[test]fn ridge_constant(){let x=vec![vec![3.;8];4];let f=fit(&x,&[0.1,0.2,0.3,0.4]);assert_eq!(f.sd,vec![0.;8]);assert_eq!(f.coef,vec![0.;8]);near(f.predict(&[3.;8]),0.25_f64.tanh());}
 #[test]fn ridge_nonconstant(){let mut x=vec![vec![0.;8];4];for(i,r)in x.iter_mut().enumerate(){r[0]=i as f64;}let f=fit(&x,&[0.,1.,2.,3.]);near(f.coef[0],1.25_f64.sqrt()/1.1);near(f.predict(&x[0]),(1.5_f64-1.5/1.1).tanh());}
}
