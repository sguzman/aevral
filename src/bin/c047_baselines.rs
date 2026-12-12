//! C047 frozen train-only classical controls and development predictions.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const H:[usize;4]=[1,6,24,168];
const TARGET:[&str;4]=["return","rv","quote","trades"];
const RECIPES:[&str;6]=["reference","training_mean","calendar_mean","multiscale","ridge_l1","ridge_l10"];
#[derive(Clone)]
struct Row{origin:i64, hour:usize, day:usize, past:[[f64;4];4], future:[f64;4]}
fn transform(t:usize,v:f64)->f64{match t{0=>v,1=>v.max(1e-12).ln(),_=>v.ln_1p()}}
fn inverse(t:usize,v:f64)->f64{match t{0=>v,1=>v.exp(),_=>v.exp_m1()}}
fn floor(t:usize,v:f64)->f64{assert!(v.is_finite());match t{0=>v,1=>v.max(1e-12),_=>v.max(0.)}}
fn features(r:&Row,t:usize)->[f64;8]{
 let a=std::f64::consts::TAU*r.hour as f64/24.;
 let b=std::f64::consts::TAU*r.day as f64/7.;
 [transform(t,r.past[0][t]),transform(t,r.past[1][t]),transform(t,r.past[2][t]),transform(t,r.past[3][t]),a.sin(),a.cos(),b.sin(),b.cos()]
}
fn solve(mut a:[[f64;8];8],mut b:[f64;8])->[f64;8]{
 for i in 0..8{
  let k=(i..8).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();
  a.swap(i,k);b.swap(i,k);let pivot=a[i][i];assert!(pivot.abs()>1e-12&&pivot.is_finite());
  for j in i..8{a[i][j]/=pivot;}b[i]/=pivot;
  for k in 0..8{if k!=i{let f=a[k][i];for j in i..8{a[k][j]-=f*a[i][j];}b[k]-=f*b[i];}}
 }assert!(b.iter().all(|v|v.is_finite()));b
}
struct Fit{mean:[f64;8],sd:[f64;8],ym:f64,coef:[[f64;8];2],global:f64,calendar:[f64;168],res:[f64;2]}
fn standardized(x:[f64;8],m:[f64;8],s:[f64;8])->[f64;8]{std::array::from_fn(|i|if s[i]==0.{0.}else{(x[i]-m[i])/s[i]})}
fn fit(rows:&[Row],t:usize)->Fit{
 let n=rows.len() as f64;assert!(n>0.);
 let mut m=[0.;8];let mut ym=0.;let mut global=0.;let mut sums=[0.;168];let mut counts=[0usize;168];
 for r in rows{let x=features(r,t);for i in 0..8{m[i]+=x[i]/n;}ym+=transform(t,r.future[t])/n;global+=r.future[t]/n;let k=r.day*24+r.hour;sums[k]+=r.future[t];counts[k]+=1;}
 let mut s=[0.;8];for r in rows{let x=features(r,t);for i in 0..8{s[i]+=(x[i]-m[i]).powi(2)/n;}}
 for v in &mut s{*v=v.sqrt();} // exact constant predictors detected independently of rounding in means
 let first=features(&rows[0],t);
 for i in 0..8{if rows.iter().all(|r|features(r,t)[i]==first[i]){s[i]=0.;}}
 let mut a=[[0.;8];8];let mut b=[0.;8];
 for r in rows{let x=standardized(features(r,t),m,s);let y=transform(t,r.future[t])-ym;
  for i in 0..8{b[i]+=x[i]*y/n;for j in 0..8{a[i][j]+=x[i]*x[j]/n;}}
 }
 let mut coef=[[0.;8];2];let mut res=[0.0_f64;2];
 for (k,pen) in [0.01,0.1].into_iter().enumerate(){let mut mat=a;for i in 0..8{mat[i][i]+=pen;}coef[k]=solve(mat,b);
  for i in 0..8{let e=(0..8).map(|j|mat[i][j]*coef[k][j]).sum::<f64>()-b[i];res[k]=res[k].max(e.abs());}
  assert!(res[k]<=1e-8*(1.+b.iter().map(|x|x.abs()).fold(0.,f64::max)));
 }
 let calendar=std::array::from_fn(|i|(sums[i]+24.*global)/(counts[i] as f64+24.));
 Fit{mean:m,sd:s,ym,coef,global,calendar,res}
}
fn pred(f:&Fit,r:&Row,t:usize,h:usize)->[f64;6]{
 let k=H.iter().position(|&x|x==h).unwrap();let x=standardized(features(r,t),f.mean,f.sd);
 let mut y=[0.;6];y[0]=if t==0{0.}else{r.past[k][t]};y[1]=f.global;y[2]=f.calendar[r.day*24+r.hour];
 y[3]=(0..4).map(|i|[0.5,0.25,0.15,0.10][i]*r.past[i][t]*h as f64/H[i] as f64).sum();
 for k in 0..2{y[4+k]=inverse(t,f.ym+(0..8).map(|i|x[i]*f.coef[k][i]).sum::<f64>());}
 y.map(|v|floor(t,v))
}
fn main(){
 let args:Vec<_>=env::args().collect();assert_eq!(args.len(),4);
 let mut groups:BTreeMap<(String,usize),[Vec<Row>;2]>=BTreeMap::new();let mut last:BTreeMap<(String,usize,usize),i64>=BTreeMap::new();
 for (i,l) in BufReader::new(File::open(&args[1]).unwrap()).lines().enumerate(){let l=l.unwrap();if i==0{continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
  let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("unknown partition")};
  let sym=x[0].to_owned();assert!(sym=="BTCUSDT"||sym=="ETHUSDT");let h:usize=x[2].parse().unwrap();assert!(H.contains(&h));
  let o:i64=x[3].parse().unwrap();let cutoff=if p==0{1704067200}else{1735689600};assert!(o+h as i64*3600<cutoff);
  assert!(o>=if p==0{1578441600}else{1704067200});
  let hour:usize=x[4].parse().unwrap();let day:usize=x[5].parse().unwrap();assert!(hour<24&&day<7);
  if let Some(prev)=last.insert((sym.clone(),h,p),o){assert!(o>prev);}
  let past=std::array::from_fn(|a|std::array::from_fn(|b|x[6+4*a+b].parse::<f64>().unwrap()));
  let future=std::array::from_fn(|b|x[22+b].parse::<f64>().unwrap());
  assert!(past.iter().chain(std::iter::once(&future)).all(|r|r.iter().enumerate().all(|(t,v)|v.is_finite()&&(t==0||*v>=0.))));
  groups.entry((sym,h)).or_default()[p].push(Row{origin:o,hour,day,past,future});
 }
 assert_eq!(groups.len(),8);
 let mut out=BufWriter::new(File::create(&args[2]).unwrap());let mut diag=BufWriter::new(File::create(&args[3]).unwrap());
 writeln!(out,"symbol,horizon_hours,target,recipe,origin_epoch,prediction").unwrap();
 writeln!(diag,"symbol,horizon_hours,target,recipe,train_n,dev_n,normal_residual").unwrap();
 let mut total=0;
 for ((sym,h),rows) in groups{let k=H.iter().position(|&x|x==h).unwrap();assert_eq!(rows[0].len(),[32289,32214,31944,29880][k]);assert_eq!(rows[1].len(),[8783,8778,8760,8616][k]);
  for t in 0..4{let f=fit(&rows[0],t);
   for k in 0..2{writeln!(diag,"{sym},{h},{},{},{},{},{:.17e}",TARGET[t],RECIPES[k+4],rows[0].len(),rows[1].len(),f.res[k]).unwrap();}
   for r in &rows[1]{let y=pred(&f,r,t,h);
    for k in 0..6{writeln!(out,"{sym},{h},{},{},{},{:.17e}",TARGET[t],RECIPES[k],r.origin,y[k]).unwrap();total+=1;}
   }
  }
 }
 assert_eq!(total,1676976);out.flush().unwrap();diag.flush().unwrap();
 println!("PASS_PREDICT 32 192 64 {total} zero assessment");
}
#[cfg(test)]mod tests{use super::*;#[test]fn solver_identity(){let mut a=[[0.;8];8];for i in 0..8{a[i][i]=2.;}assert_eq!(solve(a,[4.;8]),[2.;8]);}
#[test]fn transforms(){for t in 0..4{assert!((inverse(t,transform(t,2.0))-2.).abs()<1e-12);}}}
