//! C054 M03 matched-cohort ridge forecasts. Development outcomes never parsed.
use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const SYM:[&str;2]=["BTCUSDT","ETHUSDT"];
const HS:[usize;4]=[1,6,24,168];
const HEAD:[&str;5]=["point","direction","rv","quote","trades"];
const REC:[&str;4]=["spot","basis","derivatives_activity","all_derivatives"];
const DIM:[usize;4]=[24,27,26,29];
const TRAIN:[[usize;4];2]=[[31881,31806,31536,29472],[32217,32142,31872,29808]];
const START:i64=1577836800;
const DEV:i64=1704067200;
const END:i64=1735689600;
const EPS:f64=1e-12;
#[derive(Clone,Debug,PartialEq)]
struct Row{o:i64,x:[f64;29],past:[[f64;3];4],y:Option<[f64;5]>}
fn hour(o:i64)->usize{(o/3600%24) as usize}
fn day(o:i64)->usize{((o/86400+3)%7) as usize}
fn bucket(o:i64)->usize{day(o)*24+hour(o)}
fn number(s:&str)->f64{let v=s.parse::<f64>().unwrap();assert!(v.is_finite());v}
fn nonneg(s:&str)->f64{let v=number(s);assert!(v>=0.);v}
fn count(s:&str)->f64{s.parse::<u64>().unwrap() as f64}
fn header()->String{
 let mut s=String::from("symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc");
 for h in HS {for v in ["return","rv","quote","trades"]{s.push_str(&format!(",past_{v}_{h}"));}}
 s.push_str(",future_return,future_rv,future_quote,future_trades,trade_spot_log_basis,mark_index_log_spread,mark_spot_log_spread,futures_quote_1,futures_trades_1");s
}
fn parse(x:&[&str],train:bool)->Row{
 assert_eq!(x.len(),31);
 let o=x[3].parse::<i64>().unwrap();
 assert_eq!(x[4].parse::<usize>().unwrap(),hour(o));
 assert_eq!(x[5].parse::<usize>().unwrap(),day(o));
 let mut design=[0.;29];let mut past=[[0.;3];4];
 for j in 0..4{
  let k=6+4*j;let r=number(x[k]);let v=nonneg(x[k+1]);let q=nonneg(x[k+2]);let n=count(x[k+3]);
  past[j]=[v,q,n];let var=v.max(EPS);
  design[5*j..5*j+5].copy_from_slice(&[r,var.ln(),q.ln_1p(),n.ln_1p(),r/var.sqrt()]);
 }
 let a=std::f64::consts::TAU*hour(o) as f64/24.;
 let b=std::f64::consts::TAU*day(o) as f64/7.;
 design[20..24].copy_from_slice(&[a.sin(),a.cos(),b.sin(),b.cos()]);
 design[24..29].copy_from_slice(&[number(x[26]),number(x[27]),number(x[28]),nonneg(x[29]).ln_1p(),count(x[30]).ln_1p()]);
 assert!(design.iter().all(|v|v.is_finite()));
 let y=if train{
  let r=number(x[22]);Some([r,if r>0.{1.}else{0.},nonneg(x[23]).max(EPS).ln(),nonneg(x[24]).ln_1p(),count(x[25]).ln_1p()])
 }else{None};
 Row{o,x:design,past,y}
}
type Data=[[[Vec<Row>;4];2];2];
fn load(path:&str)->Data{
 let mut d:Data=std::array::from_fn(|_|std::array::from_fn(|_|std::array::from_fn(|_|Vec::new())));
 let mut lines=BufReader::new(File::open(path).unwrap()).lines();
 assert_eq!(lines.next().unwrap().unwrap(),header());
 let mut prev=None;
 for line in lines{
  let l=line.unwrap();let f:Vec<_>=l.split(',').collect();assert_eq!(f.len(),31);
  let s=SYM.iter().position(|&v|v==f[0]).unwrap();
  let p=match f[1]{"train"=>0,"development"=>1,_=>panic!("partition")};
  let h=f[2].parse::<usize>().unwrap();let k=HS.iter().position(|&v|v==h).unwrap();
  let o=f[3].parse::<i64>().unwrap();
  let (lo,hi)=if p==0{(1578441600,DEV)}else{(DEV,END)};
  assert!(o%3600==0&&o>=lo&&o-168*3600-300>=START&&o+h as i64*3600<hi);
  let key=(s,p,k,o);assert!(prev.map_or(true,|v|key>v));prev=Some(key);
  d[s][p][k].push(parse(&f,p==0));
 }
 for s in 0..2{for k in 0..4{
  assert_eq!(d[s][0][k].len(),TRAIN[s][k]);assert_eq!(d[s][1][k].len(),8784-HS[k]);
  for(i,r)in d[s][1][k].iter().enumerate(){assert_eq!(r.o,DEV+i as i64*3600);}
 }}
 d
}
fn col(recipe:usize,j:usize)->usize{if recipe==2&&j>=24{j+3}else{j}}
struct Cal{global:f64,counts:[usize;168],offset:[f64;168]}
fn calibration(rows:&[Row],head:usize)->Cal{
 assert!(!rows.is_empty());
 let global=rows.iter().map(|r|r.y.unwrap()[head]).sum::<f64>()/rows.len() as f64;
 let mut counts=[0;168];let mut sums=[0.;168];
 for r in rows{let k=bucket(r.o);counts[k]+=1;sums[k]+=r.y.unwrap()[head];}
 let offset=std::array::from_fn(|k|(sums[k]+24.*global)/(counts[k] as f64+24.));
 assert!(global.is_finite()&&offset.iter().all(|v|v.is_finite()));
 Cal{global,counts,offset}
}
fn offset(c:&Cal,head:usize,o:i64)->f64{if head>=3{c.offset[bucket(o)]}else{0.}}
fn inverse(head:usize,z:f64)->f64{
 assert!(z.is_finite());
 let p=match head{0=>z,1=>z.clamp(0.,1.),2=>z.exp().max(EPS),3|4=>z.exp_m1().max(0.),_=>panic!("head")};
 assert!(p.is_finite());p
}
fn sanity(r:&Row,c:&Cal,head:usize,k:usize)->f64{
 match head{0=>0.,1=>c.global,2=>r.past[k][0].max(EPS),3=>r.past[k][1],4=>r.past[k][2],_=>panic!("head")}
}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let p=b.len();
 for i in 0..p{
  let k=(i..p).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();
  a.swap(i,k);b.swap(i,k);
  let v=a[i][i];assert!(v.is_finite()&&v.abs()>1e-12);
  for j in i..p{a[i][j]/=v;}b[i]/=v;
  for k in 0..p{if k!=i{let f=a[k][i];for j in i..p{let t=a[i][j];a[k][j]-=f*t;}let t=b[i];b[k]-=f*t;}}
 }
 assert!(b.iter().all(|v|v.is_finite()));b
}
// Shared standardized design and Gram matrix for five heads. Each recipe
// still has its own fixed ridge fit per head, on exactly the same train keys.
struct Design{mean:Vec<f64>,sd:Vec<f64>,z:Vec<Vec<f64>>,gram:Vec<Vec<f64>>,recipe:usize}
fn design(rows:&[Row],recipe:usize)->Design{
 let p=DIM[recipe];let n=rows.len() as f64;
 let mean:Vec<_>=(0..p).map(|j|rows.iter().map(|r|r.x[col(recipe,j)]).sum::<f64>()/n).collect();
 let sd:Vec<_>=(0..p).map(|j|{
  let k=col(recipe,j);
  if rows.iter().all(|r|r.x[k]==rows[0].x[k]){0.}
  else{let s=(rows.iter().map(|r|(r.x[k]-mean[j]).powi(2)).sum::<f64>()/n).sqrt();assert!(s.is_finite()&&s>0.);s}
 }).collect();
 let z:Vec<Vec<f64>>=rows.iter().map(|r|(0..p).map(|j|if sd[j]==0.{0.}else{(r.x[col(recipe,j)]-mean[j])/sd[j]}).collect()).collect();
 let mut gram=vec![vec![0.;p];p];
 for r in &z{for i in 0..p{for j in 0..=i{gram[i][j]+=r[i]*r[j]/n;}}}
 for i in 0..p{for j in 0..i{gram[j][i]=gram[i][j];}gram[i][i]+=0.1;}
 Design{mean,sd,z,gram,recipe}
}
struct Fit{coef:Vec<f64>,ym:f64,res:f64}
fn fit(d:&Design,y:&[f64])->Fit{
 let n=y.len() as f64;let p=d.mean.len();assert_eq!(d.z.len(),y.len());
 let ym=y.iter().sum::<f64>()/n;assert!(ym.is_finite());
 let mut rhs=vec![0.;p];
 for (r,t) in d.z.iter().zip(y){for j in 0..p{rhs[j]+=r[j]*(t-ym)/n;}}
 let mut coef=solve(d.gram.clone(),rhs.clone());
 for j in 0..p{if d.sd[j]==0.{coef[j]=0.;}}
 let res=(0..p).map(|i|((0..p).map(|j|d.gram[i][j]*coef[j]).sum::<f64>()-rhs[i]).abs()).fold(0.,f64::max);
 assert!(res.is_finite()&&res<=1e-8*(1.+rhs.iter().map(|v|v.abs()).fold(0.,f64::max)));
 Fit{coef,ym,res}
}
fn prediction(d:&Design,f:&Fit,r:&Row)->f64{
 f.ym+(0..d.mean.len()).map(|j|if d.sd[j]==0.{0.}else{(r.x[col(d.recipe,j)]-d.mean[j])/d.sd[j]*f.coef[j]}).sum::<f64>()
}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),6,"matched forecasts sanity calibration fits");
 let data=load(&a[1]);
 let mut pred=BufWriter::new(File::create(&a[2]).unwrap());
 let mut san=BufWriter::new(File::create(&a[3]).unwrap());
 let mut cal=BufWriter::new(File::create(&a[4]).unwrap());
 let mut fits=BufWriter::new(File::create(&a[5]).unwrap());
 writeln!(pred,"symbol,horizon_hours,head,origin_epoch,recipe,transformed_prediction,prediction").unwrap();
 writeln!(san,"symbol,horizon_hours,head,origin_epoch,prediction").unwrap();
 writeln!(cal,"symbol,horizon_hours,head,bucket,train_n,offset").unwrap();
 writeln!(fits,"symbol,horizon_hours,head,recipe,train_n,dev_n,feature_index,mean,sd,coefficient,y_mean,normal_residual").unwrap();
 let(mut tasks,mut models,mut np,mut ns,mut nc,mut nf)=(0,0,0,0,0,0);
 for(s,sym)in SYM.into_iter().enumerate(){for(k,h)in HS.into_iter().enumerate(){
  let train=&data[s][0][k];let dev=&data[s][1][k];let nt=train.len();let nd=dev.len();
  let designs:Vec<_>=(0..4).map(|j|design(train,j)).collect();
  for(head,name)in HEAD.into_iter().enumerate(){
   tasks+=1;let c=calibration(train,head);
   writeln!(cal,"{sym},{h},{name},-1,{nt},{:.17e}",c.global).unwrap();nc+=1;
   if head>=3{
    assert_eq!(c.counts.iter().sum::<usize>(),nt);
    for b in 0..168{writeln!(cal,"{sym},{h},{name},{b},{},{:.17e}",c.counts[b],c.offset[b]).unwrap();nc+=1;}
   }
   let y:Vec<_>=train.iter().map(|r|r.y.unwrap()[head]-offset(&c,head,r.o)).collect();
   let ff:Vec<_>=designs.iter().map(|d|fit(d,&y)).collect();
   for j in 0..4{
    models+=1;let d=&designs[j];let f=&ff[j];let recipe=REC[j];
    for i in 0..DIM[j]{
     writeln!(fits,"{sym},{h},{name},{recipe},{nt},{nd},{i},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",d.mean[i],d.sd[i],f.coef[i],f.ym,f.res).unwrap();nf+=1;
    }
   }
   for r in dev{
    assert!(r.y.is_none());let o=r.o;let sp=sanity(r,&c,head,k);
    writeln!(san,"{sym},{h},{name},{o},{sp:.17e}").unwrap();ns+=1;
    for j in 0..4{
     let recipe=REC[j];let z=prediction(&designs[j],&ff[j],r)+offset(&c,head,o);
     let p=inverse(head,z);
     writeln!(pred,"{sym},{h},{name},{o},{recipe},{z:.17e},{p:.17e}").unwrap();np+=1;
    }
   }
  }
 }}
 assert_eq!((tasks,models,np,ns,nc,nf),(40,160,1397480,349370,2728,4240));
 for w in [&mut pred,&mut san,&mut cal,&mut fits]{w.flush().unwrap();}
 println!("PASS_C054_PREDICT {tasks} {models} {np} {ns} {nc} {nf} zero assessment");
}
#[cfg(test)]
mod tests{
 use super::*;
 fn sample()->Vec<String>{
  let mut v=vec!["1".to_string();31];v[0]="BTCUSDT".into();v[1]="development".into();v[2]="1".into();v[3]=DEV.to_string();v[4]=hour(DEV).to_string();v[5]=day(DEV).to_string();v
 }
 #[test]fn development_targets_never_parsed(){
  let mut a=sample();let b=parse(&a.iter().map(String::as_str).collect::<Vec<_>>(),false);
  for i in 22..26{a[i]="not-a-number".into();}
  let c=parse(&a.iter().map(String::as_str).collect::<Vec<_>>(),false);assert_eq!(b,c);
  let mut r=b.clone();r.y=Some([0.,1.,0.,2.,3.]);let tr=vec![r.clone(),r];
  let d=design(&tr,3);let f=fit(&d,&[2.,4.]);
  assert_eq!(prediction(&d,&f,&b),prediction(&d,&f,&c));assert_eq!(prediction(&d,&f,&c),3.);
  assert!(d.sd.iter().all(|&v|v==0.)&&f.coef.iter().all(|&v|v==0.));
 }
 #[test]fn shrinkage_and_inverse(){
  let a=sample();let mut r=parse(&a.iter().map(String::as_str).collect::<Vec<_>>(),false);
  r.y=Some([0.,0.,0.,2.,3.]);let mut q=r.clone();q.o+=3600;q.y=Some([0.,1.,0.,4.,5.]);
  let c=calibration(&[r.clone(),q],3);
  assert_eq!(c.global,3.);assert_eq!(c.offset[bucket(r.o)],74./25.);
  assert_eq!(c.offset[(bucket(r.o)+2)%168],3.);
  assert_eq!(inverse(1,-2.),0.);assert_eq!(inverse(1,2.),1.);assert_eq!(inverse(2,-100.),EPS);assert_eq!(inverse(3,-2.),0.);
  assert_eq!(col(2,24),27);assert_eq!(col(2,25),28);
 }
}
