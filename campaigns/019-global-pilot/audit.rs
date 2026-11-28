use std::{fs::File,io::{BufRead,BufReader},path::Path,collections::{BTreeMap,BTreeSet}};
fn lines(p:&Path)->impl Iterator<Item=String>{BufReader::new(File::open(p).unwrap()).lines().map(Result::unwrap)}
fn num(x:&str)->f64{let v:f64=x.parse().unwrap();assert!(v.is_finite());v}
fn close(a:f64,b:f64){assert!((a-b).abs()<1e-8,"metric mismatch {a} {b}")}
fn rank(v:&[f64],p:f64)->f64{let q=p*v.len()as f64;let n=if(q-q.round()).abs()<1e-10{q.round()}else{q.ceil()};v[(n as usize).clamp(1,v.len())-1]}
#[derive(Default)]
struct Sum{n:usize,abs:f64,sq:f64,crps:f64,coverage:[usize;4],width:[f64;4]}
impl Sum{
 fn add(&mut self,y:f64,p:f64,s:Option<&[f64]>){
  self.n+=1;let e=y-p;self.abs+=e.abs();self.sq+=e*e;
  if let Some(v)=s{
   assert_eq!(v.len(),99);assert!(v.windows(2).all(|w|w[0]<=w[1]));assert_eq!(p,v[49]);
   let a=v.iter().map(|x|(x-y).abs()).sum::<f64>()/99.;
   let b=v.windows(2).enumerate().map(|(i,w)|((i+1)*(98-i))as f64*(w[1]-w[0])).sum::<f64>()/9801.;
   self.crps+=a-b;
   for(i,c)in [0.5,0.8,0.9,0.95].into_iter().enumerate(){let l=rank(v,(1.-c)/2.);let u=rank(v,(1.+c)/2.);self.coverage[i]+=usize::from(l<=y&&y<=u);self.width[i]+=u-l;}
  }
 }
 fn verify(&self,p:&[&str],prob:bool){
  assert_eq!(p.len(),14);assert_eq!(p[2].parse::<usize>().unwrap(),self.n);
  let n=self.n as f64;close(num(p[3]),self.abs/n);close(num(p[4]),(self.sq/n).sqrt());
  if prob{close(num(p[5]),self.crps/n);for i in 0..4{close(num(p[6+i*2]),self.coverage[i]as f64/n);close(num(p[7+i*2]),self.width[i]/n);}}
  else{assert!(p[5..].iter().all(|s|s.is_empty()));}
 }
}

fn leap(y:i64)->bool{y%4==0&&(y%100!=0||y%400==0)}
fn months(y:i64)->[i64;12]{[31,if leap(y){29}else{28},31,30,31,30,31,31,30,31,30,31]}
fn minute(s:&str)->i64{
 let y=s[..4].parse::<i64>().unwrap();let m=s[5..7].parse::<usize>().unwrap();let d=s[8..10].parse::<i64>().unwrap();
 let h=s[11..13].parse::<i64>().unwrap();let n=s[14..16].parse::<i64>().unwrap();
 assert!((2000..=2026).contains(&y)&&(1..=12).contains(&m)&&(1..=months(y)[m-1]).contains(&d)&&(0..24).contains(&h)&&(0..60).contains(&n));
 ((2000..y).map(|k|if leap(k){366}else{365}).sum::<i64>()+months(y)[..m-1].iter().sum::<i64>()+d-1)*1440+h*60+n
}
fn calendar(t:i64)->(usize,usize){
 let mut day=t/1440;let mut y=2000;
 while day>=if leap(y){366}else{365}{day-=if leap(y){366}else{365};y+=1;}
 let mut m=0;for days in months(y){if day<days{break}day-=days;m+=1;}
 (m,(t%1440/60)as usize)
}
fn optional(s:&str,lo:f64,hi:f64)->Option<f64>{s.trim().parse::<f64>().ok().filter(|v|v.is_finite()&&(lo..=hi).contains(v))}
#[derive(Clone,Copy,PartialEq,Debug)]
struct Obs{t:Option<f64>,d:Option<f64>,p:Option<f64>,w:Option<[f64;2]>}
impl Obs{fn complete(self)->bool{self.t.is_some()&&self.d.is_some()&&self.p.is_some()&&self.w.is_some()}}
fn read_source(dir:&Path,provider:&str)->(BTreeMap<i64,Obs>,BTreeSet<i64>){
 let mut reports=BTreeMap::new();let mut conflicts=BTreeSet::new();
 for year in 2015..=2025{
  let mut rows=lines(&dir.join(format!("{provider}-{year}.csv"))).filter(|s|!s.trim().is_empty()&&!s.starts_with('#'));
  let header=rows.next().unwrap();let cols:Vec<_>=header.split(',').collect();
  let ix=|name:&str|cols.iter().position(|x|*x==name).unwrap();
  let [sid,valid,tmp,dew,alti,dir,speed]=["station","valid","tmpf","dwpf","alti","drct","sknt"].map(ix);
  for row in rows{
   let c:Vec<_>=row.split(',').collect();assert_eq!(c.len(),cols.len());assert_eq!(c[sid],provider);
   let t=minute(c[valid]);assert_eq!(&c[valid][..4],year.to_string());
   let s=optional(c[speed],0.,200.);let a=optional(c[dir],0.,360.);
   let w=match(s,a){(Some(0.),_)=>Some([0.,0.]),(Some(v),Some(a))=>{let a=a.to_radians();let v=v*0.514444444444;Some([-v*a.sin(),-v*a.cos()])},_=>None};
   let obs=Obs{t:optional(c[tmp],-130.,150.).map(|v|(v-32.)*5./9.),d:optional(c[dew],-130.,150.).map(|v|(v-32.)*5./9.),p:optional(c[alti],25.,34.).map(|v|v*33.8638866667),w};
   if conflicts.contains(&t){continue}
   if let Some(old)=reports.insert(t,obs){if old!=obs{conflicts.insert(t);reports.insert(t,Obs{t:None,d:None,p:None,w:None});}}
  }
 }
 (reports,conflicts)
}
fn main(){
 let args:Vec<_>=std::env::args().collect();assert_eq!(args.len(),8,"audit SNAPSHOT PROVIDER ASSESSMENT MODEL MATCHED TRAIN_MATCHED COVERAGE_CSV");
 let source=Path::new(&args[1]);let provider=&args[2];let dir=Path::new(&args[3]);let id=args[4].as_str();assert!(matches!(id,"mlp"|"p13"));
 let expected:usize=args[5].parse().unwrap();let train_expected:usize=args[6].parse().unwrap();
 let (raw,conflicts)=read_source(source,provider);
 let archived_conflicts:BTreeSet<_>=lines(Path::new(&args[7])).filter(|l|l.starts_with("conflict,")).map(|l|minute(l.split(',').nth(2).unwrap())).collect();assert_eq!(conflicts,archived_conflicts);
 let first=minute("2015-01-01 00:00")+60;let cutoff=minute("2025-01-01 00:00");let end=minute("2026-01-01 00:00");
 let bins:Vec<_>=(first..end).step_by(60).map(|t|raw.range(t-59..=t).next_back().map(|(_,v)|*v)).collect();
 let mut climate=[[0.;24];12];let mut counts=[[0usize;24];12];
 for(i,b)in bins.iter().enumerate(){let t=first+i as i64*60;if t>=cutoff{break}if let Some(v)=b.and_then(|v|v.t){let(m,h)=calendar(t);climate[m][h]+=v;counts[m][h]+=1;}}
 let mut climrows=lines(&dir.join("climatology.csv"));assert_eq!(climrows.next().unwrap(),"month,hour,count,mean");
 for m in 0..12{for h in 0..24{let l=climrows.next().unwrap();let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),4);assert_eq!(p[0].parse::<usize>().unwrap(),m+1);assert_eq!(p[1].parse::<usize>().unwrap(),h);assert_eq!(p[2].parse::<usize>().unwrap(),counts[m][h]);assert!(counts[m][h]>0);climate[m][h]/=counts[m][h]as f64;close(num(p[3]),climate[m][h]);}}assert!(climrows.next().is_none());
 let mut origins=Vec::new();let mut train=0;
 for i in 71..bins.len()-24{
  let t=first+i as i64*60;
  if !bins[i-71..=i+24].iter().all(|v|v.is_some_and(|b|b.t.is_some()))||!bins[i].unwrap().complete(){continue}
  if t+1440<cutoff{train+=1;}else if t+60>=cutoff&&t+1440<end{origins.push(i);}
 }
 assert_eq!(train,train_expected);assert_eq!(origins.len(),expected);
 let mut rows=lines(&dir.join("predictions.csv"));assert_eq!(rows.next().unwrap(),"origin,lead,target,persistence,daily,climatology,point,I,L,R,M");
 let prob=id=="p13";let mut dist=prob.then(||lines(&dir.join("distribution.csv")));
 if let Some(d)=&mut dist{assert_eq!(d.next().unwrap(),format!("origin,lead,{}",(0..99).map(|i|format!("s{i}")).collect::<Vec<_>>().join(",")));}
 let names=[id,"persistence","daily","climatology"];
 let mut sums:[[Sum;25];4]=std::array::from_fn(|_|std::array::from_fn(|_|Sum::default()));
 let mut quarters:[[Sum;4];4]=std::array::from_fn(|_|std::array::from_fn(|_|Sum::default()));
 for i in origins{
  let t=first+i as i64*60;
  for h in 1..=24{
   let l=rows.next().unwrap();let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),11);assert_eq!(p[0].parse::<i64>().unwrap(),t);assert_eq!(p[1].parse::<usize>().unwrap(),h);
   let y=bins[i+h].unwrap().t.unwrap();let last=bins[i].unwrap().t.unwrap();let daily=bins[i+h-24].unwrap().t.unwrap();let(m,hour)=calendar(t+60*h as i64);
   close(num(p[2]),y);close(num(p[3]),last);close(num(p[4]),daily);close(num(p[5]),climate[m][hour]);
   let support=dist.as_mut().map(|d|{let l=d.next().unwrap();let q:Vec<_>=l.split(',').collect();assert_eq!(q.len(),101);assert_eq!(q[..2],p[..2]);for b in &p[7..]{num(b);}q[2..].iter().map(|v|num(v)).collect::<Vec<_>>()});
   if !prob{assert!(p[7..].iter().all(|x|x.is_empty()));}
   let values=[num(p[6]),last,daily,climate[m][hour]];
   for j in 0..4{let s=if j==0{support.as_deref()}else{None};sums[j][0].add(y,values[j],s);sums[j][h].add(y,values[j],s);quarters[j][m/3].add(y,values[j],s);}
  }
 }
 assert!(rows.next().is_none());if let Some(d)=&mut dist{assert!(d.next().is_none());}
 for(file,period,is_quarter)in [("metrics.csv","lead",false),("quarter-metrics.csv","quarter",true)]{
  let mut rows=lines(&dir.join(file));assert_eq!(rows.next().unwrap(),format!("model,{period},n,mae,rmse,crps,coverage50,width50,coverage80,width80,coverage90,width90,coverage95,width95"));
  for j in 0..4{for k in 0..if is_quarter{4}else{25}{let l=rows.next().unwrap();let p:Vec<_>=l.split(',').collect();assert_eq!(p[0],names[j]);assert_eq!(p[1].parse::<usize>().unwrap(),k+usize::from(is_quarter));let s=if is_quarter{&quarters[j][k]}else{&sums[j][k]};s.verify(&p,j==0&&prob);}}
  assert!(rows.next().is_none());
 }
 println!("independent-audit,{provider},{id},{},pass",expected*24);
}
