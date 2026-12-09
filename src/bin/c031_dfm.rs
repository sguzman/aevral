//! C031 M02 locked causal dynamic-factor forecasting.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,RidgeSystem};
#[path="../inflation/dynamic_factor.rs"] mod dynamic_factor;
use dynamic_factor::{Params,V,K};
fn month(s:&str)->i32{let (y,m)=s.split_once('-').unwrap();let m=m.parse::<i32>().unwrap();assert!((1..=12).contains(&m));y.parse::<i32>().unwrap()*12+m-1}
use std::{collections::{BTreeMap,BTreeSet},env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::{Path,PathBuf}};
const TARGETS:[&str;2]=["PCPI_SA_FIRST_VINTAGE_MOM","PCPIX_SA_FIRST_VINTAGE_MOM"];
#[derive(Clone)]struct Row{origin:String,available:String,partition:String,fold:String,x:Vec<Option<f64>>,y:f64}
#[derive(Default)]struct Metric{n:usize,ab:f64,sq:f64,bias:f64,missing:usize,folds:usize}
impl Metric{fn add(&mut self,e:f64,miss:usize){self.n+=1;self.ab+=e.abs();self.sq+=e*e;self.bias+=e;self.missing+=miss;}
fn merge(&mut self,m:&Self){self.n+=m.n;self.ab+=m.ab;self.sq+=m.sq;self.bias+=m.bias;self.missing+=m.missing;self.folds+=1;}
fn write(&self,w:&mut impl Write,t:&str,h:usize,f:&str,r:&str){assert!(self.n>0);let n=self.n as f64;writeln!(w,"{t},{h},{f},{r},{},{:.17},{:.17},{:.17},{}",self.n,self.ab/n,(self.sq/n).sqrt(),self.bias/n,self.missing).unwrap();}}
fn lines(p:&Path)->impl Iterator<Item=String>{BufReader::new(File::open(p).unwrap()).lines().map(|l|l.unwrap())}
fn num(s:&str)->Option<f64>{if s.is_empty(){None}else{let v:f64=s.parse().unwrap();assert!(v.is_finite());Some(v)}}
fn output(o:&Path,n:&str,header:&str)->BufWriter<File>{let mut w=BufWriter::new(File::create(o.join(n)).unwrap());writeln!(w,"{header}").unwrap();w}
fn main(){
 let a=env::args_os().collect::<Vec<_>>();assert_eq!(a.len(),5,"usage: preassessment.csv origin-features.csv feature-blocks.csv output");
 let out=PathBuf::from(&a[4]);fs::create_dir_all(&out).unwrap();
 let mut flags=BTreeMap::new();let mut fl=lines(Path::new(&a[3]));assert_eq!(fl.next().unwrap(),"feature,observation_frequency");
 for l in fl{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),2);assert!(["M","Q"].contains(&r[1]));assert!(flags.insert(r[0].to_owned(),r[1].to_owned()).is_none());}
 assert_eq!(flags.len(),850);
 let mut pf=lines(Path::new(&a[2]));let head=pf.next().unwrap();let columns=head.split(',').collect::<Vec<_>>();assert_eq!(columns.len(),869);assert_eq!(columns[0],"origin_et_month");
 let mut names=(2..14).map(|j|format!("lag{j}")).collect::<Vec<_>>();
 let mut selected=vec![];let mut monthly=vec![];let mut quarterly=vec![];
 for (j,&name) in columns.iter().enumerate().skip(1){if let Some(f)=flags.get(name){let i=names.len();names.push(name.to_owned());selected.push(j);if f=="M"{monthly.push(i)}else{quarterly.push(i)}}else{assert!(name.starts_with("PCPI__")||name.starts_with("PCPIX__"));}}
 assert_eq!((names.len(),monthly.len(),quarterly.len()),(862,318,532));let mut panel=BTreeMap::new();
 for l in pf{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),869);let row=selected.iter().map(|j|num(r[*j])).collect::<Vec<_>>();assert!(panel.insert(r[0].to_owned(),row).is_none());}assert_eq!(panel.len(),322);
 let mut groups:BTreeMap<(String,usize),Vec<Row>>=BTreeMap::new();let mut keys=BTreeSet::new();let mut pre=lines(Path::new(&a[1]));let h=pre.next().unwrap();
 assert_eq!(h,format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|j|format!("lag{j}")).collect::<Vec<_>>().join(",")));
 for l in pre{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),47);assert!(TARGETS.contains(&r[0]));assert!(["train","development","gap"].contains(&r[7]));assert!(r[5]<="2021-01-01");
 let h:usize=r[3].parse().unwrap();assert!([1,3,6,12,24].contains(&h));assert!(keys.insert((r[0].to_owned(),h,r[2].to_owned())));
 let mut x=r[10..22].iter().map(|s|num(s)).collect::<Vec<_>>();x.extend_from_slice(panel.get(r[2]).expect("panel origin"));assert_eq!(x.len(),862);
 groups.entry((r[0].into(),h)).or_default().push(Row{origin:r[2].into(),available:r[5].into(),partition:r[7].into(),fold:r[8].into(),x,y:num(r[46]).unwrap()});}
 assert_eq!(keys.len(),2428);assert_eq!(groups.len(),10);
 let blocks=vec![("monthly",monthly),("quarterly",quarterly)];
 let mut pred=output(&out,"development-predictions.csv","target,horizon,fold,recipe,origin,prediction_pp,actual_pp,missing_features");
 let mut fits=output(&out,"fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,intercept,normal_residual,transition_pairs,filtered_origins,error");
 let mut coeff=output(&out,"coefficients.csv","target,horizon,fold,recipe,feature,weight");
 let mut prep=output(&out,"preprocessing.csv","target,horizon,fold,block,feature,status,finite,mean,scale");
 let mut elig=output(&out,"eligibility.csv","target,horizon,fold,block,n_train,n_dev,candidate,kept,coverage_dropped,constant_dropped,duplicate_dropped");
 let mut metrics=output(&out,"development-metrics.csv","target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features");
 let mut par=output(&out,"transition.csv","target,horizon,fold,block,factor,a,q_base,pairs");
 let mut obspar=output(&out,"observation.csv","target,horizon,fold,block,feature,h1,h2,h3,r");
 let mut states=output(&out,"states.csv","target,horizon,fold,recipe,origin,n_observed,f1,f2,f3,p11,p12,p13,p22,p23,p33");
 let mut scaling=output(&out,"factor-scaling.csv","target,horizon,fold,recipe,factor,mean,scale");
 let(mut attempts,mut passed,mut np,mut nm)=(0,0,0,0);
 for ((t,h),mut rows) in groups{rows.sort_by(|a,b|a.origin.cmp(&b.origin));let mut pooled:BTreeMap<String,Metric>=BTreeMap::new();
 for (f,cut,nbase,nd) in [("D1","2012-01-01",144,36),("D2","2015-01-01",180,24),("D3","2017-01-01",204,24)]{
 let tr=rows.iter().filter(|r|r.origin.as_str()<&cut[..7]&&r.available.as_str()<=cut&&r.partition!="gap").collect::<Vec<_>>();
 let dev=rows.iter().filter(|r|r.partition=="development"&&r.fold==f).collect::<Vec<_>>();assert_eq!(tr.len(),nbase-h);assert_eq!(dev.len(),nd);
 let x=tr.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let y=tr.iter().map(|r|r.y).collect::<Vec<_>>(); for (block,indices) in &blocks{
 let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());assert_eq!(p.decisions.len(),indices.len());
 let c=p.decisions.iter().filter(|r|r.1=="coverage").count();let k=p.decisions.iter().filter(|r|r.1=="constant").count();let d=p.decisions.iter().filter(|r|r.1=="duplicate").count();
 assert_eq!(c+k+d+p.columns.len(),indices.len());
 writeln!(elig,"{t},{h},{f},{block},{},{},{},{},{c},{k},{d}",tr.len(),dev.len(),indices.len(),p.columns.len()).unwrap();
 let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();
 for (name,status,finite) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},,").unwrap()}}
 let train=tr.iter().map(|r|p.columns.iter().map(|c|r.x[c.index].map(|v|(v-c.mean)/c.scale)).collect::<Vec<_>>()).collect::<Vec<_>>();
 let dates=tr.iter().map(|r|month(&r.origin)).collect::<Vec<_>>();
 let params=Params::estimate(&train,&dates);
 if let Ok(v)=&params{
 for j in 0..K{writeln!(par,"{t},{h},{f},{block},{},{:.17e},{:.17e},{}",j+1,v.a[j],v.q[j],v.pairs).unwrap();}
 for (i,col) in p.columns.iter().enumerate(){writeln!(obspar,"{t},{h},{f},{block},{},{:.17e},{:.17e},{:.17e},{:.17e}",col.name,v.h[i][0],v.h[i][1],v.h[i][2],v.r[i]).unwrap();}
 }
 for (scale,tag) in [(0.25,"025"),(1.0,"1")]{
 let recipe=format!("{block}_dfm3_q{tag}");attempts+=1;
 let result=(||->Result<(regularized::RidgeModel,Vec<Vec<f64>>,usize),String>{
 let par=params.as_ref().map_err(|e|e.clone())?;let mut state=par.initial(scale)?;let mut history:BTreeMap<String,V>=BTreeMap::new();let mut prior=None;
 let last=&dev.last().expect("development rows").origin;
 for (date,row) in &panel{if date>last{break;}let m=month(date);if let Some(old)=prior{if m!=old+1{return Err("panel month gap".into());}}prior=Some(m);
 let obs=p.columns.iter().map(|c|row[c.index-12].map(|v|(v-c.mean)/c.scale)).collect::<Vec<_>>();
 let count=par.step(&mut state,&obs,scale)?;let v=state.mean;let q=state.cov;history.insert(date.clone(),v);
 writeln!(states,"{t},{h},{f},{recipe},{date},{count},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",v[0],v[1],v[2],q[0][0],q[0][1],q[0][2],q[1][1],q[1][2],q[2][2]).unwrap();
 }
 let train=tr.iter().map(|r|history[&r.origin]).collect::<Vec<_>>();let n=train.len() as f64;
 let means:V=std::array::from_fn(|j|train.iter().map(|v|v[j]).sum::<f64>()/n);
 let scales:V=std::array::from_fn(|j|(train.iter().map(|v|(v[j]-means[j]).powi(2)).sum::<f64>()/n).sqrt());
 if scales.iter().any(|v|!v.is_finite()||*v<=1e-12){return Err("constant filtered factor".into());}
 for j in 0..K{writeln!(scaling,"{t},{h},{f},{recipe},{},{:.17e},{:.17e}",j+1,means[j],scales[j]).unwrap();}
 let standard=|v:&V|(0..K).map(|j|(v[j]-means[j])/scales[j]).collect::<Vec<_>>();
 let z=train.iter().map(standard).collect::<Vec<_>>();
 let zd=dev.iter().map(|r|standard(&history[&r.origin])).collect::<Vec<_>>();
 let model=RidgeSystem::new(&z,&y)?.fit(0.1)?;Ok((model,zd,history.len()))
 })();
 match result{
 Err(e)=>writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},kalman_ridge,failed,,,,,{}",tr.len(),p.columns.len(),e.replace(',',";")).unwrap(),
 Ok((model,zd,origins))=>{passed+=1;writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},kalman_ridge,passed,{:.17e},{:.17e},{},{origins},",tr.len(),p.columns.len(),model.intercept,model.residual,params.as_ref().unwrap().pairs).unwrap();
 for (j,w) in model.weights.iter().enumerate(){writeln!(coeff,"{t},{h},{f},{recipe},factor{},{w:.17e}",j+1).unwrap();}
 let mut m=Metric::default();for (r,z) in dev.iter().zip(&zd){let miss=p.columns.iter().filter(|c|r.x[c.index].is_none()).count();let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{miss}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }
 }
 }
 for (recipe,m) in pooled{if m.folds==3{assert_eq!(m.n,84);m.write(&mut metrics,&t,h,"ALL",&recipe);nm+=1;}}
 }
 assert_eq!(attempts,120);if passed==120{assert_eq!(np,3360);assert_eq!(nm,160);}
 for w in [&mut pred,&mut fits,&mut coeff,&mut prep,&mut elig,&mut metrics,&mut par,&mut obspar,&mut states,&mut scaling]{w.flush().unwrap();}
 println!("C031 M02 development only attempts={attempts} passed={passed} failed={} predictions={np} metrics={nm}; no assessment outcome read",attempts-passed);
}
