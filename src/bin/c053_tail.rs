//! C053 frozen train-only tail probabilities. Development target values never parsed.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const H:[usize;4]=[1,6,24,168];
const N:[[usize;4];2]=[[32289,32214,31944,29880],[8783,8778,8760,8616]];
const SYM:[&str;2]=["BTCUSDT","ETHUSDT"];
const PART:[&str;2]=["train","development"];
const EVENT:[&str;4]=["lower_return","upper_return","drawdown","large_move"];
const REC:[&str;5]=["empirical_static","calendar_rate","empirical_persistence","empirical_multiscale","ridge_event"];
const SCALE:[&str;2]=["persistence","multiscale"];
type Features=[[f64;4];4];
#[derive(Clone,Copy)]
struct Row{o:i64,f:Features,y:Option<[f64;3]>}
fn symbol(x:&str)->usize{SYM.iter().position(|&v|v==x).expect("symbol")}
fn part(x:&str)->usize{PART.iter().position(|&v|v==x).expect("partition")}
fn horizon(x:&str)->usize{let h=x.parse::<usize>().unwrap();H.iter().position(|&v|v==h).expect("horizon")}
fn origin(x:&str,p:usize,k:usize)->i64{
 let o=x.parse::<i64>().unwrap();let(lo,hi)=if p==0{(1578441600,1704067200)}else{(1704067200,1735689600)};
 assert!(o%3600==0&&o>=lo&&o+H[k]as i64*3600<hi);o
}
fn parse_target(x:&[&str],p:usize)->Option<[f64;3]>{
 if p==1{return None}
 let v:[f64;3]=std::array::from_fn(|j|x[4+j].parse().unwrap());
 assert!(v.iter().all(|v|v.is_finite())&&v[1]>=0.&&v[2]>=0.);Some(v)
}
fn load(features:&str,targets:&str)->[[[Vec<Row>;4];2];2]{
 let mut cache:BTreeMap<(usize,usize,i64),Features>=BTreeMap::new();
 let mut header=String::from("symbol,partition,origin_epoch");
 for h in H{for v in ["return","rv","drawdown","large_move"]{header.push_str(&format!(",past_{v}_{h}"));}}
 let mut last=None;
 for(i,line)in BufReader::new(File::open(features).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,header);continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),19);
  let s=symbol(x[0]);let p=part(x[1]);let o=origin(x[2],p,0);let key=(s,p,o);
  assert!(last.map_or(true,|v|key>v));last=Some(key);
  let f:Features=std::array::from_fn(|j|std::array::from_fn(|k|x[3+4*j+k].parse().unwrap()));
  assert!(f.iter().all(|r|r.iter().all(|v|v.is_finite())&&r[1..].iter().all(|v|*v>=0.)));
  assert!(cache.insert(key,f).is_none());
 }
 assert_eq!(cache.len(),82144);
 let mut rows:[[[Vec<Row>;4];2];2]=std::array::from_fn(|_|std::array::from_fn(|_|std::array::from_fn(|_|Vec::new())));
 let mut last=None;
 for(i,line)in BufReader::new(File::open(targets).unwrap()).lines().enumerate(){
  let l=line.unwrap();if i==0{assert_eq!(l,"symbol,partition,horizon_hours,origin_epoch,future_return,future_drawdown,future_large_move");continue}
  let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),7);
  let s=symbol(x[0]);let p=part(x[1]);let k=horizon(x[2]);let o=origin(x[3],p,k);let key=(s,p,k,o);
  assert!(last.map_or(true,|v|key>v));last=Some(key);
  let f=cache[&(s,p,o)];let y=parse_target(&x,p);
  rows[s][p][k].push(Row{o,f,y});
 }
 for s in 0..2{for p in 0..2{for k in 0..4{
  assert_eq!(rows[s][p][k].len(),N[p][k]);
  for(i,r)in rows[s][p][k].iter().enumerate(){
   assert_eq!(r.o,rows[1-s][p][k][i].o);
   assert_eq!(r.y.is_some(),p==0);
   if p==1{assert_eq!(r.o,1704067200+i as i64*3600);}
  }
 }}}
 for (&(s,p,o),_) in &cache{assert!(rows[s][p][0].binary_search_by_key(&o,|r|r.o).is_ok());}
 rows
}
fn value(r:&Row,e:usize)->f64{r.y.expect("training only")[if e<2{0}else{e-1}]}
fn is_event(y:f64,q:f64,e:usize)->bool{if e==0{y<q}else{y>q}}
fn rank(n:usize,e:usize)->usize{assert!(n>0);(n*if e==0{5}else{95}+99)/100-1}
fn hour(o:i64)->usize{((o/3600)%24)as usize}
fn day(o:i64)->usize{((o/86400+3)%7)as usize}
fn bucket(o:i64)->usize{24*day(o)+hour(o)}
fn scale(r:&Row,k:usize)->[f64;2]{
 let rv=r.f.map(|v|v[1]);
 let sm=(0..4).map(|j|[0.5,0.25,0.15,0.10][j]*rv[j]*H[k]as f64/H[j]as f64).sum::<f64>().max(1e-12).sqrt();
 let sp=rv[k].max(1e-12).sqrt();assert!(sp.is_finite()&&sm.is_finite());[sp,sm]
}
fn design(r:&Row,e:usize)->Vec<f64>{
 let mut x:Vec<_>=r.f.iter().map(|v|v[1].max(1e-12).ln()).collect();
 x.extend(r.f.iter().map(|v|if e<2{v[0]}else{v[e].max(1e-6).ln()}));
 let a=std::f64::consts::TAU*hour(r.o)as f64/24.;let b=std::f64::consts::TAU*day(r.o)as f64/7.;
 x.extend([a.sin(),a.cos(),b.sin(),b.cos()]);assert!(x.iter().all(|v|v.is_finite()));x
}
fn empirical_count(z:&[f64],mu:f64,s:f64,q:f64,e:usize)->usize{
 assert!(s>0.&&s.is_finite());
 if e==0{z.partition_point(|v|mu+s*v<q)}else{z.len()-z.partition_point(|v|mu+s*v<=q)}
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
 assert_eq!(p,12);assert!(x.iter().all(|r|r.len()==p&&r.iter().all(|v|v.is_finite()))&&y.iter().all(|v|v.is_finite()));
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
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),8,"features targets forecasts thresholds calendar fits residuals");
 let rows=load(&a[1],&a[2]);
 let mut out=BufWriter::new(File::create(&a[3]).unwrap());
 let mut th=BufWriter::new(File::create(&a[4]).unwrap());
 let mut cal=BufWriter::new(File::create(&a[5]).unwrap());
 let mut diag=BufWriter::new(File::create(&a[6]).unwrap());
 let mut res=BufWriter::new(File::create(&a[7]).unwrap());
 writeln!(out,"symbol,horizon_hours,event,origin_epoch,recipe,probability,event_count").unwrap();
 writeln!(th,"symbol,horizon_hours,event,train_n,rank,threshold,location,event_n,tie_n,rate").unwrap();
 writeln!(cal,"symbol,horizon_hours,event,bucket,train_n,event_n,probability").unwrap();
 writeln!(diag,"symbol,horizon_hours,event,feature_index,train_n,mean,sd,coefficient,y_mean,normal_residual").unwrap();
 writeln!(res,"symbol,horizon_hours,event,scale,rank,value").unwrap();
 let(mut np,mut nt,mut nc,mut nf,mut nr,mut nfit)=(0,0,0,0,0,0);
 for(s,sym)in SYM.into_iter().enumerate(){for(k,h)in H.into_iter().enumerate(){
  let tr=&rows[s][0][k];let de=&rows[s][1][k];let n=tr.len();
  let train_scales:Vec<_>=tr.iter().map(|r|scale(r,k)).collect();
  for(e,event)in EVENT.into_iter().enumerate(){
   let y:Vec<_>=tr.iter().map(|r|value(r,e)).collect();
   let mut sorted=y.clone();sorted.sort_by(f64::total_cmp);let ix=rank(n,e);let q=sorted[ix];
   let mu=if e<2{y.iter().sum::<f64>()/n as f64}else{0.};
   let ey:Vec<_>=y.iter().map(|&v|if is_event(v,q,e){1.}else{0.}).collect();
   let ne=ey.iter().filter(|&&v|v==1.).count();let ties=y.iter().filter(|&&v|v==q).count();
   assert!(ne>0&&ne<n&&mu.is_finite());let rate=ne as f64/n as f64;
   writeln!(th,"{sym},{h},{event},{n},{ix},{q:.17e},{mu:.17e},{ne},{ties},{rate:.17e}").unwrap();nt+=1;
   let mut bcnt=[0usize;168];let mut ecnt=[0usize;168];
   for(r,&v)in tr.iter().zip(&ey){let b=bucket(r.o);bcnt[b]+=1;ecnt[b]+=v as usize;}
   let calendar:[f64;168]=std::array::from_fn(|i|(ecnt[i]as f64+24.*rate)/(bcnt[i]as f64+24.));
   for i in 0..168{writeln!(cal,"{sym},{h},{event},{i},{},{},{:.17e}",bcnt[i],ecnt[i],calendar[i]).unwrap();nc+=1;}
   let zs:[Vec<f64>;2]=std::array::from_fn(|j|{
    let mut z:Vec<_>=y.iter().zip(&train_scales).map(|(&v,s)|(v-mu)/s[j]).collect();
    assert!(z.iter().all(|v|v.is_finite()));z.sort_by(f64::total_cmp);z
   });
   for j in 0..2{for(i,v)in zs[j].iter().enumerate(){writeln!(res,"{sym},{h},{event},{},{i},{v:.17e}",SCALE[j]).unwrap();nr+=1;}}
   let x:Vec<_>=tr.iter().map(|r|design(r,e)).collect();let f=fit(&x,&ey);
   assert_eq!(f.ym,rate);nfit+=1;
   for i in 0..12{writeln!(diag,"{sym},{h},{event},{i},{n},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",f.mean[i],f.sd[i],f.coef[i],f.ym,f.res).unwrap();nf+=1;}
   for r in de{
    assert!(r.y.is_none());let sc=scale(r,k);
    let cp=empirical_count(&zs[0],mu,sc[0],q,e);let cm=empirical_count(&zs[1],mu,sc[1],q,e);
    let values=[rate,calendar[bucket(r.o)],cp as f64/n as f64,cm as f64/n as f64,f.predict(&design(r,e)).clamp(0.,1.)];
    let counts=[Some(ne),None,Some(cp),Some(cm),None];
    for j in 0..5{
     let p=values[j];assert!(p.is_finite()&&(0. ..=1.).contains(&p));
     write!(out,"{sym},{h},{event},{},{},{p:.17e},",r.o,REC[j]).unwrap();
     if let Some(v)=counts[j]{write!(out,"{v}").unwrap();}writeln!(out).unwrap();np+=1;
    }
   }
  }
 }}
 assert_eq!((np,nt,nc,nf,nr,nfit),(1397480,32,5376,384,2021232,32));
 out.flush().unwrap();th.flush().unwrap();cal.flush().unwrap();diag.flush().unwrap();res.flush().unwrap();
 println!("PASS_TAIL_PREDICT 32 160 32 1397480 2021232 zero assessment");
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn rank_and_ties(){assert_eq!(rank(20,0),0);assert_eq!(rank(21,0),1);assert_eq!(rank(20,1),18);let z=[-2.,-1.,0.,0.,1.,2.];assert_eq!(empirical_count(&z,1.,2.,1.,0),2);assert_eq!(empirical_count(&z,1.,2.,1.,1),2);assert_eq!(empirical_count(&z,1.,2.,100.,0),6);assert_eq!(empirical_count(&z,1.,2.,100.,2),0);assert!(!is_event(1.,1.,0)&&!is_event(1.,1.,3));}
 #[test]fn strict_transform_matches_brute(){let z=[-3.,-1.,-0.1,0.,0.,0.1,1.,3.];for mu in [-1.,0.,0.2]{for s in [1e-6,0.3,1.,10.]{for v in z{let q=mu+s*v;for e in 0..4{assert_eq!(empirical_count(&z,mu,s,q,e),z.iter().filter(|&&x|is_event(mu+s*x,q,e)).count());}}}}}
 #[test]fn unreadable_dev(){let x=["BTCUSDT","development","1","1704067200","INVALID","INVALID","INVALID"];assert!(parse_target(&x,1).is_none());}
 #[test]fn feature_design(){let r=Row{o:1704067200,f:[[0.1,0.,0.,0.01];4],y:None};let x=design(&r,2);assert_eq!(x.len(),12);assert_eq!(x[0],1e-12_f64.ln());assert_eq!(x[4],1e-6_f64.ln());assert_eq!(scale(&r,0),[1e-6;2]);assert_eq!(bucket(r.o),0);}
 #[test]fn constant_ridge(){let x=vec![vec![3.;12];4];let f=fit(&x,&[0.,1.,0.,0.]);assert_eq!(f.coef,vec![0.;12]);assert_eq!(f.predict(&x[0]),0.25);}
}
