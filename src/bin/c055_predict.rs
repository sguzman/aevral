//! C055 matched multivariate architecture tournament, blind development inputs.
use aevral::c055_neural::{self as neural,Network};
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write},process::{Command,Stdio}};
const SYMS:[&str;2]=["BTCUSDT","ETHUSDT"];
const HS:[usize;4]=[1,6,24,168];
const HEADS:[&str;3]=["rv","quote","trades"];
const REC:[&str;5]=["prior_reference","joint_ridge","random_feature_ridge","single_mlp","joint_mlp"];
const TRAIN:[usize;4]=[32289,32214,31944,29880];
const DEV:i64=1704067200;
const END:i64=1735689600;
const EPS:f64=1e-12;
type Writer=BufWriter<File>;
#[derive(Clone,Debug,PartialEq)]
struct Row{o:i64,bucket:usize,x:[f64;20],y:Option<[f64;3]>}
fn finite(s:&str)->f64{let x=s.parse::<f64>().unwrap();assert!(x.is_finite());x}
fn nonneg(s:&str)->f64{let x=finite(s);assert!(x>=0.);x}
fn count(s:&str)->f64{s.parse::<u64>().unwrap() as f64}
fn header()->String{
 let mut s="symbol,partition,horizon_hours,origin_epoch,hour_utc,weekday_utc".to_string();
 for h in HS{for v in ["return","rv","quote","trades"]{s.push_str(&format!(",past_{v}_{h}"));}}
 s.push_str(",future_return,future_rv,future_quote,future_trades");s
}
fn parse(f:&[&str],training:bool)->Row{
 assert_eq!(f.len(),26);
 let o=f[3].parse::<i64>().unwrap();
 let hour=(o/3600%24) as usize;let day=((o/86400+3)%7) as usize;
 assert_eq!(f[4].parse::<usize>().unwrap(),hour);
 assert_eq!(f[5].parse::<usize>().unwrap(),day);
 let mut x=[0.;20];
 for j in 0..4{
  let k=6+4*j;let r=finite(f[k]);let v=nonneg(f[k+1]).max(EPS);
  x[5*j..5*j+5].copy_from_slice(&[r,v.ln(),nonneg(f[k+2]).ln_1p(),count(f[k+3]).ln_1p(),r/v.sqrt()]);
 }
 assert!(x.iter().all(|v|v.is_finite()));
 // No development target field is accessed, even for validation.
 let y=if training{Some([nonneg(f[23]).max(EPS).ln(),nonneg(f[24]).ln_1p(),count(f[25]).ln_1p()])}else{None};
 Row{o,bucket:24*day+hour,x,y}
}
type Panel=[[[Vec<Row>;4];2];2];
fn load(path:&str)->Panel{
 let mut d:Panel=std::array::from_fn(|_|std::array::from_fn(|_|std::array::from_fn(|_|Vec::new())));
 let mut lines=BufReader::new(File::open(path).unwrap()).lines();
 assert_eq!(lines.next().unwrap().unwrap(),header());
 let mut prev=None;
 for line in lines{
  let l=line.unwrap();let f:Vec<_>=l.split(',').collect();assert_eq!(f.len(),26);
  let s=SYMS.iter().position(|v|*v==f[0]).unwrap();
  let p=match f[1]{"train"=>0,"development"=>1,_=>panic!("partition")};
  let h=f[2].parse::<usize>().unwrap();let k=HS.iter().position(|v|*v==h).unwrap();
  let o=f[3].parse::<i64>().unwrap();
  let(lo,hi)=if p==0{(1578441600,DEV)}else{(DEV,END)};
  assert!(o%3600==0&&o>=lo&&o-168*3600-300>=1577836800&&o+h as i64*3600<hi);
  let key=(s,p,k,o);assert!(prev.map_or(true,|v|key>v));prev=Some(key);
  d[s][p][k].push(parse(&f,p==0));
 }
 for k in 0..4{for p in 0..2{
  let n=if p==0{TRAIN[k]}else{8784-HS[k]};
  assert_eq!(d[0][p][k].len(),n);assert_eq!(d[1][p][k].len(),n);
  for(i,(a,b))in d[0][p][k].iter().zip(&d[1][p][k]).enumerate(){
   assert_eq!((a.o,a.bucket),(b.o,b.bucket));
   if p==1{assert_eq!(a.o,DEV+i as i64*3600);assert!(a.y.is_none()&&b.y.is_none());}
  }
 }}
 d
}
fn inputs(a:&[Row],b:&[Row])->Vec<f64>{
 let mut x=Vec::with_capacity(a.len()*44);
 for(a,b)in a.iter().zip(b){
  assert_eq!((a.o,a.bucket),(b.o,b.bucket));
  x.extend(a.x);x.extend(b.x);
  let hour=std::f64::consts::TAU*(a.bucket%24) as f64/24.;
  let day=std::f64::consts::TAU*(a.bucket/24) as f64/7.;
  x.extend([hour.sin(),hour.cos(),day.sin(),day.cos()]);
 }
 x
}
#[derive(Debug)]
struct Scale{mean:Vec<f64>,sd:Vec<f64>}
impl Scale{
 fn fit(x:&[f64],p:usize)->Self{
  assert!(p>0&&x.len()%p==0&&!x.is_empty());
  let n=(x.len()/p) as f64;let mut mean=vec![0.;p];let mut sd=vec![0.;p];let mut constant=vec![true;p];
  for r in x.chunks_exact(p){for j in 0..p{mean[j]+=r[j];constant[j]&=r[j]==x[j];}}
  for v in &mut mean{*v/=n;}
  for r in x.chunks_exact(p){for j in 0..p{let d=r[j]-mean[j];sd[j]+=d*d;}}
  for j in 0..p{sd[j]=if constant[j]{0.}else{(sd[j]/n).sqrt()};assert!(mean[j].is_finite()&&sd[j].is_finite()&&(constant[j]||sd[j]>0.));}
  Self{mean,sd}
 }
 fn apply(&self,x:&mut[f64]){
  let p=self.mean.len();assert_eq!(x.len()%p,0);
  for r in x.chunks_exact_mut(p){for j in 0..p{r[j]=if self.sd[j]==0.{0.}else{(r[j]-self.mean[j])/self.sd[j]};assert!(r[j].is_finite());}}
 }
 fn write(&self,w:&mut Writer,h:usize,kind:&str)->usize{
  for j in 0..self.mean.len(){writeln!(w,"{h},{kind},{j},{:.17e},{:.17e}",self.mean[j],self.sd[j]).unwrap();}
  self.mean.len()
 }
}
struct Season{global:[f64;6],offset:[[f64;168];6],counts:[usize;168]}
impl Season{
 fn fit(a:&[Row],b:&[Row])->Self{
  let n=a.len();assert!(n>0&&n==b.len());
  let mut global=[0.;6];let mut sums=[[0.;168];6];let mut counts=[0;168];
  for(a,b)in a.iter().zip(b){
   assert_eq!(a.bucket,b.bucket);let k=a.bucket;counts[k]+=1;
   for(j,v)in a.y.unwrap().into_iter().chain(b.y.unwrap()).enumerate(){global[j]+=v;sums[j][k]+=v;}
  }
  for v in &mut global{*v/=n as f64;}
  let offset=std::array::from_fn(|j|std::array::from_fn(|k|(sums[j][k]+24.*global[j])/(counts[k] as f64+24.)));
  assert!(global.iter().all(|v|v.is_finite())&&offset.iter().flatten().all(|v|v.is_finite()));
  Self{global,offset,counts}
 }
 fn get(&self,j:usize,k:usize)->f64{if j%3==0{0.}else{self.offset[j][k]}}
 fn residual(&self,a:&[Row],b:&[Row])->Vec<f64>{
  let mut y=Vec::with_capacity(a.len()*6);
  for(a,b)in a.iter().zip(b){for(j,v)in a.y.unwrap().into_iter().chain(b.y.unwrap()).enumerate(){y.push(v-self.get(j,a.bucket));}}
  y
 }
 fn write(&self,w:&mut Writer,h:usize,n:usize)->usize{
  assert_eq!(self.counts.iter().sum::<usize>(),n);let mut rows=0;
  for j in 0..6{
   writeln!(w,"{h},{j},-1,{n},{:.17e}",self.global[j]).unwrap();rows+=1;
   if j%3!=0{for k in 0..168{writeln!(w,"{h},{j},{k},{},{:.17e}",self.counts[k],self.offset[j][k]).unwrap();rows+=1;}}
  }rows
 }
}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let p=b.len();
 for i in 0..p{
  let k=(i..p).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();
  a.swap(i,k);b.swap(i,k);let v=a[i][i];assert!(v.is_finite()&&v.abs()>1e-12);
  for j in i..p{a[i][j]/=v;}b[i]/=v;
  for k in 0..p{if k!=i{let v=a[k][i];for j in i..p{let t=a[i][j];a[k][j]-=v*t;}let t=b[i];b[k]-=v*t;}}
 }assert!(b.iter().all(|v|v.is_finite()));b
}
struct Ridge{intercept:f64,coef:Vec<f64>,res:f64}
impl Ridge{
 fn predict(&self,x:&[f64])->f64{assert_eq!(x.len(),self.coef.len());self.intercept+x.iter().zip(&self.coef).map(|(a,b)|a*b).sum::<f64>()}
}
fn ridge(x:&[f64],p:usize,y:&[f64],constant:&[bool])->Vec<Ridge>{
 let n=x.len()/p;assert_eq!(x.len(),n*p);assert_eq!(y.len(),n*6);assert_eq!(constant.len(),p);
 let nf=n as f64;let mut gram=vec![vec![0.;p];p];
 for r in x.chunks_exact(p){for i in 0..p{for j in 0..=i{gram[i][j]+=r[i]*r[j]/nf;}}}
 for i in 0..p{for j in 0..i{gram[j][i]=gram[i][j];}gram[i][i]+=0.1;}
 (0..6).map(|head|{
  let intercept=y.chunks_exact(6).map(|r|r[head]).sum::<f64>()/nf;
  let mut rhs=vec![0.;p];
  for(r,t)in x.chunks_exact(p).zip(y.chunks_exact(6)){for j in 0..p{rhs[j]+=r[j]*(t[head]-intercept)/nf;}}
  let mut coef=solve(gram.clone(),rhs.clone());
  for j in 0..p{if constant[j]{coef[j]=0.;}}
  let res=(0..p).map(|i|(gram[i].iter().zip(&coef).map(|(a,b)|a*b).sum::<f64>()-rhs[i]).abs()).fold(0.,f64::max);
  assert!(res.is_finite()&&res<=1e-8*(1.+rhs.iter().map(|v|v.abs()).fold(0.,f64::max)));
  Ridge{intercept,coef,res}
 }).collect()
}
fn projection(x:&[f64],w:&[f64])->Vec<f64>{x.chunks_exact(44).flat_map(|r|neural::project(r,w,16)).collect()}
fn combined(x:&[f64],p:&[f64])->Vec<f64>{
 assert_eq!(x.len()/44,p.len()/16);
 x.chunks_exact(44).zip(p.chunks_exact(16)).flat_map(|(a,b)|a.iter().chain(b).copied()).collect()
}
fn inverse(j:usize,q:f64,scale:&Scale,season:&Season,b:usize)->f64{
 assert!(q.is_finite());let z=scale.mean[j]+scale.sd[j]*q+season.get(j,b);
 let v=if j%3==0{z.exp().max(EPS)}else{z.exp_m1().max(0.)};
 assert!(z.is_finite()&&v.is_finite());v
}
type RefKey=(usize,usize,usize,i64);
fn references(path:&str,activity:bool,out:&mut BTreeMap<RefKey,f64>){
 let targets:&[&str]=if activity{&["quote","trades"]}else{&["return","rv","quote","trades"]};
 let recipes:&[&str]=if activity{&["persistence","champion","seasonal_own","joint_activity","own_volatility","cross_activity","combined","seasonal_combined"]}else{&["reference","training_mean","calendar_mean","multiscale","ridge_l1","ridge_l10"]};
 let mut lines=BufReader::new(File::open(path).unwrap()).lines();
 assert_eq!(lines.next().unwrap().unwrap(),"symbol,horizon_hours,target,recipe,origin_epoch,prediction");
 let mut n=0;
 for(s,sym)in SYMS.into_iter().enumerate(){for(k,h)in HS.into_iter().enumerate(){for &target in targets{
  for i in 0..8784-h{let o=DEV+3600*i as i64;for &rec in recipes{
   let l=lines.next().unwrap().unwrap();let f:Vec<_>=l.split(',').collect();assert_eq!(f.len(),6);
   assert_eq!(f[0],sym);assert_eq!(f[1].parse::<usize>().unwrap(),h);assert_eq!(f[2],target);assert_eq!(f[3],rec);assert_eq!(f[4].parse::<i64>().unwrap(),o);
   let v=finite(f[5]);assert!(target=="return"||v>=0.);
   if target=="rv"{assert!(v>=EPS);}
   let chosen=if activity{if h==24&&(s==0||target=="quote"){"seasonal_combined"}else{"seasonal_own"}}else{if h==1{"multiscale"}else{"ridge_l10"}};
   if k<3&&(activity||target=="rv")&&rec==chosen{
    let t=HEADS.iter().position(|x|*x==target).unwrap();
    assert!(out.insert((s,k,t,o),v).is_none());
   }n+=1;
  }}
 }}}
 assert!(lines.next().is_none());assert_eq!(n,if activity{1117984}else{1676976});
}
fn permutation_hash(order:&[usize])->String{
 // No dependency or platform-native byte encoding: explicit little-endian u64.
 let mut child=Command::new("sha256sum").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
 {let mut w=BufWriter::new(child.stdin.take().unwrap());for &v in order{w.write_all(&(v as u64).to_le_bytes()).unwrap();}w.flush().unwrap();}
 let out=child.wait_with_output().unwrap();assert!(out.status.success());
 let s=String::from_utf8(out.stdout).unwrap();let d=s.split_whitespace().next().unwrap();
 assert_eq!(d.len(),64);assert!(d.bytes().all(|v|v.is_ascii_hexdigit()));d.to_owned()
}
fn params(w:&mut Writer,h:usize,model:&str,head:i32,v:impl Iterator<Item=f64>)->usize{
 let mut n=0;
 for(j,p)in v.enumerate(){assert!(p.is_finite());writeln!(w,"{h},{model},{head},{j},{p:.17e}").unwrap();n+=1;}n
}
fn open(path:&str,header:&str)->Writer{
 let mut w=BufWriter::new(File::create(path).unwrap());writeln!(w,"{header}").unwrap();w
}
struct Horizon{origins:Vec<i64>,buckets:Vec<usize>,scale:Scale,season:Season,q:Vec<[[f64;4];6]>}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),11,"blind c047 c049 forecasts scaling calibration parameters epochs permutations diagnostics");
 let d=load(&a[1]);
 let mut refs=BTreeMap::new();references(&a[2],false,&mut refs);references(&a[3],true,&mut refs);assert_eq!(refs.len(),157926);
 let mut forecast=open(&a[4],"symbol,horizon_hours,target,origin_epoch,recipe,normalized_prediction,prediction");
 let mut scaling=open(&a[5],"horizon_hours,kind,index,mean,sd");
 let mut calibration=open(&a[6],"horizon_hours,head_index,bucket,train_n,offset");
 let mut parameters=open(&a[7],"horizon_hours,model,head_index,parameter_index,value");
 let mut epochs=open(&a[8],"horizon_hours,model,head_index,epoch,steps,train_objective");
 let mut permutations=open(&a[9],"horizon_hours,epoch,train_n,sha256");
 let mut diagnostics=open(&a[10],"horizon_hours,model,head_index,train_n,dimension,normal_residual");
 let(mut ns,mut nc,mut np,mut ne,mut steps,mut nperm,mut nr,mut fits)=(0,0,0,0,0,0,0,0);
 let mut results=Vec::new();
 for(k,h)in HS[..3].iter().copied().enumerate(){
  let tr=&d[0][0][k];let otr=&d[1][0][k];let de=&d[0][1][k];let ode=&d[1][1][k];let nt=tr.len();let nd=de.len();
  let mut x=inputs(tr,otr);let mut dx=inputs(de,ode);
  let xs=Scale::fit(&x,44);xs.apply(&mut x);xs.apply(&mut dx);
  let proj=neural::glorot(44,16,neural::seed_base(h)+1);
  let mut p=projection(&x,&proj);let mut dp=projection(&dx,&proj);
  let ps=Scale::fit(&p,16);ps.apply(&mut p);ps.apply(&mut dp);
  let season=Season::fit(tr,otr);let mut y=season.residual(tr,otr);
  let ys=Scale::fit(&y,6);ys.apply(&mut y);
  ns+=xs.write(&mut scaling,h,"input")+ps.write(&mut scaling,h,"projection")+ys.write(&mut scaling,h,"residual");
  nc+=season.write(&mut calibration,h,nt);
  np+=params(&mut parameters,h,"projection",-1,proj.iter().copied());
  let cx=combined(&x,&p);let cdx=combined(&dx,&dp);
  let constant:Vec<_>=xs.sd.iter().map(|v|*v==0.).collect();
  let cc:Vec<_>=constant.iter().copied().chain(ps.sd.iter().map(|v|*v==0.)).collect();
  let linear=ridge(&x,44,&y,&constant);let nonlinear=ridge(&cx,60,&y,&cc);
  for (model,ff)in [("joint_ridge",&linear),("random_feature_ridge",&nonlinear)]{
   for(j,f)in ff.iter().enumerate(){
    np+=params(&mut parameters,h,model,j as i32,std::iter::once(f.intercept).chain(f.coef.iter().copied()));
    writeln!(diagnostics,"{h},{model},{j},{nt},{},{:.17e}",f.coef.len(),f.res).unwrap();nr+=1;fits+=1;
   }
  }
  let orders=neural::permutations(h,nt);
  for(e,order)in orders.iter().enumerate(){writeln!(permutations,"{h},{},{nt},{}",e+1,permutation_hash(order)).unwrap();nperm+=1;}
  let mut nets=Vec::new();
  for j in 0..7{
   let head=if j==6{None}else{Some(j)};let model=if head.is_none(){"joint_mlp"}else{"single_mlp"};
   let id=head.map_or(-1,|i|i as i32);
   let cols:Vec<_>=head.map_or_else(||(0..6).collect(),|i|vec![i]);
   let mut net=Network::campaign(h,head);
   let es=net.train(&x,&y,6,&cols,&orders);
   for(e,(n,v))in es.iter().enumerate(){writeln!(epochs,"{h},{model},{id},{},{n},{v:.17e}",e+1).unwrap();ne+=1;}
   steps+=es.last().unwrap().0;np+=params(&mut parameters,h,model,id,net.params.iter().copied());
   nets.push(net);fits+=1;
  }
  let mut q=Vec::with_capacity(nd);
  for (r,cr)in dx.chunks_exact(44).zip(cdx.chunks_exact(60)){
   let joint=nets[6].predict(r);
   q.push(std::array::from_fn(|j|[linear[j].predict(r),nonlinear[j].predict(cr),nets[j].predict(r)[0],joint[j]]));
  }
  results.push(Horizon{origins:de.iter().map(|r|r.o).collect(),buckets:de.iter().map(|r|r.bucket).collect(),scale:ys,season,q});
 }
 let(mut tasks,mut nf)=(0,0);
 for(s,sym)in SYMS.into_iter().enumerate(){for(k,h)in HS[..3].iter().copied().enumerate(){for(t,target)in HEADS.into_iter().enumerate(){
  let r=&results[k];let j=s*3+t;tasks+=1;
  for(i,&o)in r.origins.iter().enumerate(){
   let refv=refs.remove(&(s,k,t,o)).unwrap();
   writeln!(forecast,"{sym},{h},{target},{o},{},,{refv:.17e}",REC[0]).unwrap();nf+=1;
   for m in 0..4{let q=r.q[i][j][m];let v=inverse(j,q,&r.scale,&r.season,r.buckets[i]);
    writeln!(forecast,"{sym},{h},{target},{o},{},{q:.17e},{v:.17e}",REC[m+1]).unwrap();nf+=1;}
  }
 }}}
 assert!(refs.is_empty());
 assert_eq!((tasks,fits,nf,ns,nc,np,ne,steps,nperm,nr),(18,57,789630,198,2034,15828,126,15876,18,36));
 for w in [&mut forecast,&mut scaling,&mut calibration,&mut parameters,&mut epochs,&mut permutations,&mut diagnostics]{w.flush().unwrap();}
 println!("PASS_C055_PREDICT {tasks} {fits} {nf} {ns} {nc} {np} {ne} {steps} {nperm} zero assessment");
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn development_isolation_and_constant_scale(){
  let mut a=vec!["1".to_string();26];a[3]=DEV.to_string();a[4]="0".into();a[5]="0".into();
  let x=parse(&a.iter().map(String::as_str).collect::<Vec<_>>(),false);
  for v in &mut a[22..]{*v="bad".into();}
  let z=parse(&a.iter().map(String::as_str).collect::<Vec<_>>(),false);assert_eq!(x,z);
  let fx=inputs(&[x.clone()],&[x]);let fz=inputs(&[z.clone()],&[z]);
  let s=Scale::fit(&fx,44);let mut p=fx;let mut q=fz;s.apply(&mut p);s.apply(&mut q);
  assert_eq!(p,q);assert!(p.iter().all(|v|*v==0.));
  let net=Network::campaign(1,None);assert_eq!(net.predict(&p),net.predict(&q));
 }
 #[test]fn ridge_and_season(){
  let r=Row{o:DEV,bucket:0,x:[0.;20],y:Some([1.,2.,3.])};
  let mut z=r.clone();z.bucket=1;z.y=Some([1.,4.,5.]);
  let s=Season::fit(&[r.clone(),z.clone()],&[r,z]);
  assert_eq!(s.global[1],3.);assert_eq!(s.get(1,0),74./25.);assert_eq!(s.get(1,2),3.);assert_eq!(s.get(0,0),0.);
  let mut y=vec![1.;12];let sc=Scale::fit(&y,6);sc.apply(&mut y);
  let f=ridge(&[0.,0.],1,&y,&[true]);assert!(f.iter().all(|v|v.coef==[0.]&&v.intercept==0.));
  assert_eq!(inverse(0,100.,&sc,&s,0),1_f64.exp());
 }
}
