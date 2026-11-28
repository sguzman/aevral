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
  let mut rows=lines(&dir.join(if provider=="LAX"{format!("LAX-{year}-01-01-{}-01-01.csv",year+1)}else{format!("{provider}-{year}.csv")})).filter(|s|!s.trim().is_empty()&&!s.starts_with('#'));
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

const RECIPES:[&str;5]=["base80","wide-control","mr14","mr91","mr364"];
// Independent direct-window feature check on a deterministic sample of origins,
// plus exhaustive availability counts and two-pass scales via sliding windows.
fn compare_scale(a:f64,b:f64){assert!((a-b).abs()<2e-5,"scale mismatch {a} {b}")}
fn check_scales(root:&Path,bins:&[Option<Obs>],train:&[usize],eval:&[usize]){
 let mut rows=lines(&root.join("extra-scales.csv"));
 assert_eq!(rows.next().unwrap(),"block,lag_start,lag_end,column,mean,sd,train_observed,eval_observed");
 let mut lo=72;
 for (j,width) in std::iter::repeat_n(24usize,11).chain(std::iter::repeat_n(168,11)).chain(std::iter::repeat_n(504,13)).enumerate(){
  let hi=lo+width;
  let mut stats=vec![[None,None,Some(0.)];bins.len()];
  let(mut count,mut sum,mut square)=(0usize,0.,0.);
  for i in 0..bins.len(){
   if let Some(v)=i.checked_sub(lo).and_then(|k|bins[k]).and_then(|b|b.t){let v=v-20.;count+=1;sum+=v;square+=v*v;}
   if let Some(v)=i.checked_sub(hi).and_then(|k|bins[k]).and_then(|b|b.t){let v=v-20.;count-=1;sum-=v;square-=v*v;}
   stats[i][2]=Some(count as f64/width as f64);
   if count*4>=width*3{let m=sum/count as f64;stats[i][0]=Some(m+20.);stats[i][1]=Some((square/count as f64-m*m).max(0.).sqrt());}
   if i%997==0{
    let direct:Vec<_>=(lo..hi).filter_map(|lag|i.checked_sub(lag).and_then(|k|bins[k]).and_then(|b|b.t)).collect();
    assert_eq!(count,direct.len());
    if count*4>=width*3{let m=direct.iter().sum::<f64>()/count as f64;let s=(direct.iter().map(|x|(x-m).powi(2)).sum::<f64>()/count as f64).sqrt();compare_scale(stats[i][0].unwrap(),m);compare_scale(stats[i][1].unwrap(),s);}
   }
  }
  for(k,name)in ["mean","sd","coverage"].into_iter().enumerate(){
   let values=train.iter().filter_map(|&i|stats[i][k]).collect::<Vec<_>>();
   let n=values.len();let mean=if n==0{0.}else{values.iter().sum::<f64>()/n as f64};
   let sd=if n==0{0.}else{(values.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n as f64).sqrt()};
   let line=rows.next().unwrap();let p:Vec<_>=line.split(',').collect();assert_eq!(p.len(),8);
   assert_eq!(p[0].parse::<usize>().unwrap(),j);assert_eq!(p[1].parse::<usize>().unwrap(),lo);assert_eq!(p[2].parse::<usize>().unwrap(),hi);assert_eq!(p[3],name);
   compare_scale(num(p[4]),mean);
   if sd>2e-5{compare_scale(num(p[5]),sd);}else{assert!(num(p[5])<=4e-5||num(p[5])==1.,"constant scale mismatch");}
   assert_eq!(p[6].parse::<usize>().unwrap(),n);assert_eq!(p[7].parse::<usize>().unwrap(),eval.iter().filter(|&&i|stats[i][k].is_some()).count());
  }
  lo=hi;
 }
 assert_eq!(lo,8736);assert!(rows.next().is_none());
}
fn main(){
 let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),9,"audit SNAPSHOT PROVIDER ICAO YEAR ASSESSMENT TRAIN_MATCHED EVAL_MATCHED COHORT_AUDIT");
 let source=Path::new(&a[1]);let provider=&a[2];let id=&a[3];let year=a[4].parse::<i64>().unwrap();assert!(matches!(year,2024|2025));let root=Path::new(&a[5]);
 let train_expected=a[6].parse::<usize>().unwrap();let expected=a[7].parse::<usize>().unwrap();
 let(raw,conflicts)=read_source(source,provider);
 let archived:BTreeSet<_>=lines(Path::new(&a[8])).filter(|l|l.starts_with("conflict,")).map(|l|minute(l.split(',').nth(2).unwrap())).collect();assert_eq!(conflicts,archived);
 if provider=="LAX"{assert!(conflicts.is_empty());}if provider=="SEA"{assert!(conflicts.iter().all(|&t|t>=minute("2023-01-01 00:00")));}
 let first=minute("2015-01-01 00:00")+60;let cutoff=minute(&format!("{year}-01-01 00:00"));let end=minute(&format!("{}-01-01 00:00",year+1));
 let bins:Vec<_>=(first..minute("2026-01-01 00:00")).step_by(60).map(|t|raw.range(t-59..=t).next_back().map(|(_,v)|*v)).collect();
 let(mut train,mut eval)=(Vec::new(),Vec::new());
 for i in 71..bins.len()-24{
  let t=first+i as i64*60;
  if !bins[i-71..=i+24].iter().all(|v|v.is_some_and(|b|b.t.is_some()))||!bins[i].unwrap().complete(){continue}
  if t+1440<cutoff{train.push(i);}else if t+60>=cutoff&&t+1440<end{eval.push(i);}
 }
 assert_eq!(train.len(),train_expected);assert_eq!(eval.len(),expected);
 check_scales(root,&bins,&train,&eval);
 let mut status=lines(&root.join("status.csv"));assert_eq!(status.next().unwrap(),"icao,year,recipe,train_origins,eval_origins,parameters,fit_seconds,status");
 for recipe in RECIPES{
  let s=status.next().unwrap();let p:Vec<_>=s.split(',').collect();assert_eq!(p.len(),8);assert_eq!(p[0],id);assert_eq!(p[1],a[4]);assert_eq!(p[2],recipe);assert_eq!(p[3].parse::<usize>().unwrap(),train_expected);assert_eq!(p[4].parse::<usize>().unwrap(),expected);assert_eq!(p[5].parse::<usize>().unwrap(),if recipe=="base80"{6744}else{13464});assert!(num(p[6])>=0.);assert_eq!(p[7],"success");
  let dir=root.join(recipe);
  let mut rows=lines(&dir.join("predictions.csv"));assert_eq!(rows.next().unwrap(),"origin,lead,target,daily,point");
  let mut scores:[[Sum;25];2]=std::array::from_fn(|_|std::array::from_fn(|_|Sum::default()));
  let mut quarters:[[Sum;4];2]=std::array::from_fn(|_|std::array::from_fn(|_|Sum::default()));
  for &i in &eval{
   let t=first+i as i64*60;
   for h in 1..=24{
    let l=rows.next().unwrap();let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),5);assert_eq!(p[0].parse::<i64>().unwrap(),t);assert_eq!(p[1].parse::<usize>().unwrap(),h);
    let y=bins[i+h].unwrap().t.unwrap();let daily=bins[i+h-24].unwrap().t.unwrap();close(num(p[2]),y);close(num(p[3]),daily);
    let q=calendar(t+60*h as i64).0/3;
    for(j,v)in [num(p[4]),daily].into_iter().enumerate(){scores[j][0].add(y,v,None);scores[j][h].add(y,v,None);quarters[j][q].add(y,v,None);}
   }
  }
  assert!(rows.next().is_none());
  for(file,period,q)in [("metrics.csv","lead",false),("quarter-metrics.csv","quarter",true)]{
   let mut rows=lines(&dir.join(file));assert_eq!(rows.next().unwrap(),format!("model,{period},n,mae,rmse,crps,coverage50,width50,coverage80,width80,coverage90,width90,coverage95,width95"));
   for k in 0..if q{4}else{25}{for(j,name)in [recipe,"daily"].into_iter().enumerate(){let l=rows.next().unwrap();let p:Vec<_>=l.split(',').collect();assert_eq!(p[0],name);assert_eq!(p[1].parse::<usize>().unwrap(),k+usize::from(q));if q{quarters[j][k].verify(&p,false)}else{scores[j][k].verify(&p,false)}}}
   assert!(rows.next().is_none());
  }
  println!("independent-audit,{id},{year},{recipe},{},pass",expected*24);
 }
 assert!(status.next().is_none());
}
