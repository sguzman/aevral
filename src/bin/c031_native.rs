//! C031 M04 locked native-frequency distributed-lag regression.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform,RidgeSystem};
#[path="../inflation/native_lags.rs"] mod native_lags;
use native_lags::{groups as lag_groups,LagDesign};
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
 let blocks=vec![("macro",(12..862).collect::<Vec<_>>())];
 let mut pred=output(&out,"development-predictions.csv","target,horizon,fold,recipe,origin,prediction_pp,actual_pp,missing_features");
 let mut fits=output(&out,"fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,intercept,normal_residual,n_monthly,n_quarterly,error");
 let mut coeff=output(&out,"coefficients.csv","target,horizon,fold,recipe,feature,weight");
 let mut prep=output(&out,"preprocessing.csv","target,horizon,fold,block,feature,status,finite,mean,scale");
 let mut elig=output(&out,"eligibility.csv","target,horizon,fold,block,n_train,n_dev,candidate,kept,coverage_dropped,constant_dropped,duplicate_dropped");
 let mut metrics=output(&out,"development-metrics.csv","target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features");
 let mut series=output(&out,"series-eligibility.csv","target,horizon,fold,series,frequency,status");
 let mut agg=output(&out,"aggregation.csv","target,horizon,fold,shape,series,frequency,w0,w1,w2,w3,mean,scale");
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
 let zdev=dev.iter().map(|r|transform(&r.x,&p.columns)).collect::<Vec<_>>();

 let kept_names=p.columns.iter().map(|c|c.name.clone()).collect::<Vec<_>>();
 let eligible=lag_groups(&kept_names,&flags);
 let selected=eligible.iter().map(|g|g.series.as_str()).collect::<BTreeSet<_>>();
 for (name,freq) in &flags{if let Some(s)=name.strip_suffix("__chg_lag0"){let status=if selected.contains(s){"kept"}else{"incomplete"};writeln!(series,"{t},{h},{f},{s},{freq},{status}").unwrap();}}
 let nmth=eligible.iter().filter(|g|g.frequency=="M").count();let nqtr=eligible.iter().filter(|g|g.frequency=="Q").count();
 assert!((23..=35).contains(&nmth));assert_eq!(nqtr,38);
 let miss=dev.iter().map(|r|eligible.iter().flat_map(|g|g.indices).filter(|i|r.x[p.columns[*i].index].is_none()).count()).collect::<Vec<_>>();
 for (shape,weights) in [("equal",[0.25;4]),("recency",[8./15.,4./15.,2./15.,1./15.])]{
 let design=LagDesign::fit(&p.z,lag_groups(&kept_names,&flags),weights);
 if let Ok(v)=&design{for a in &v.aggregates{writeln!(agg,"{t},{h},{f},{shape},{},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",a.group.series,a.group.frequency,weights[0],weights[1],weights[2],weights[3],a.mean,a.scale).unwrap();}}
 for (lambda,tag) in [(0.1,"01"),(1.,"1")]{
 let recipe=format!("native_{shape}_ridge{tag}");attempts+=1;let dim=nmth+nqtr;
 let result=(||->Result<(regularized::RidgeModel,Vec<Vec<f64>>),String>{
 let d=design.as_ref().map_err(|e|e.clone())?;let z=p.z.iter().map(|r|d.project(r)).collect::<Vec<_>>();let zd=zdev.iter().map(|r|d.project(r)).collect::<Vec<_>>();
 Ok((RidgeSystem::new(&z,&y)?.fit(lambda)?,zd))
 })();
 match result{
 Err(e)=>writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{dim},native_ridge,failed,,,,,{}",tr.len(),e.replace(',',";")).unwrap(),
 Ok((model,zd))=>{passed+=1;writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{dim},native_ridge,passed,{:.17e},{:.17e},{nmth},{nqtr},",tr.len(),model.intercept,model.residual).unwrap();
 for (a,w) in design.as_ref().unwrap().aggregates.iter().zip(&model.weights){writeln!(coeff,"{t},{h},{f},{recipe},{},{w:.17e}",a.group.series).unwrap();}
 let mut m=Metric::default();for ((r,z),count) in dev.iter().zip(&zd).zip(&miss){let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,*count);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{count}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }
 }
 }
 }
 }
 for (recipe,m) in pooled{if m.folds==3{assert_eq!(m.n,84);m.write(&mut metrics,&t,h,"ALL",&recipe);nm+=1;}}
 }
 assert_eq!(attempts,120);if passed==120{assert_eq!(np,3360);assert_eq!(nm,160);}
 for w in [&mut pred,&mut fits,&mut coeff,&mut prep,&mut elig,&mut metrics,&mut series,&mut agg]{w.flush().unwrap();}
 println!("C031 M04 development only attempts={attempts} passed={passed} failed={} predictions={np} metrics={nm}; no assessment outcome read",attempts-passed);
}
