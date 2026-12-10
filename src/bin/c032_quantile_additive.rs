//! C032 M04 joint quantile stumps and sparse additive regression.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform};
#[path="../inflation/quantile_additive.rs"] mod qa;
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
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==5||a.len()==6,"usage: preassessment.csv origin-features.csv feature-blocks.csv output [--audit-only]");let audit=a.len()==6; if audit{assert_eq!(a[5],"--audit-only");}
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
 let blocks=vec![("cpi",(0..12).collect::<Vec<_>>()),("monthly",monthly),("quarterly",quarterly),("macro",(12..862).collect::<Vec<_>>()),("combined",(0..862).collect::<Vec<_>>())];
 let mut pred=output(&out,"development-predictions.csv","target,horizon,fold,recipe,origin,prediction_pp,actual_pp,missing_features");
 let mut fits=output(&out,"fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,capacity,actual_steps,active_terms,intercept,root_loss,training_loss,error");
 let mut prep=output(&out,"preprocessing.csv","target,horizon,fold,block,feature,status,finite,mean,scale");
 let mut elig=output(&out,"eligibility.csv","target,horizon,fold,block,n_train,n_dev,candidate,kept,coverage_dropped,constant_dropped,duplicate_dropped");
 let mut metrics=output(&out,"development-metrics.csv","target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features");
 let mut qnodes=output(&out,"quantile-nodes.csv","target,horizon,fold,recipe,node,n,q10,q50,q90,loss,feature,threshold,gain");
 let mut qp=output(&out,"quantile-predictions.csv","target,horizon,fold,recipe,origin,actual_pp,q10,q50,q90,baseline_q10,baseline_q50,baseline_q90");
 let mut basis=output(&out,"basis.csv","target,horizon,fold,recipe,basis,feature,kind,mean,scale");
 let mut stages=output(&out,"stages.csv","target,horizon,fold,recipe,stage,basis,increment,gain,training_sse");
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
 let missing=dev.iter().map(|r|p.columns.iter().filter(|c|r.x[c.index].is_none()).count()).collect::<Vec<_>>();
 if audit||!["cpi","combined"].contains(block){continue;}
 let recipe=format!("{block}_quantile_stump");attempts+=1;
 match qa::QuantileTree::fit(&p.z,&y){
 Err(e)=>writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},quantile,failed,1,,,,,,{}",tr.len(),p.columns.len(),e.replace(',',";")).unwrap(),
 Ok(model)=>{passed+=1;let (ns,nl,loss)=match &model.split{None=>(0,1,model.root.loss),Some(v)=>(1,2,v.left.loss+v.right.loss)};
 writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},quantile,passed,1,{ns},{nl},{:.17e},{:.17e},{loss:.17e},",tr.len(),p.columns.len(),model.root.quantiles[1],model.root.loss).unwrap();
 let q=model.root.quantiles;
 if let Some(v)=&model.split{
 writeln!(qnodes,"{t},{h},{f},{recipe},0,{},{:.17e},{:.17e},{:.17e},{:.17e},{},{:.17e},{:.17e}",model.root.n,q[0],q[1],q[2],model.root.loss,p.columns[v.feature].name,v.threshold,v.gain).unwrap();
 for (i,l) in [(1,&v.left),(2,&v.right)]{let w=l.quantiles;writeln!(qnodes,"{t},{h},{f},{recipe},{i},{},{:.17e},{:.17e},{:.17e},{:.17e},,,",l.n,w[0],w[1],w[2],l.loss).unwrap();}
 }else{writeln!(qnodes,"{t},{h},{f},{recipe},0,{},{:.17e},{:.17e},{:.17e},{:.17e},,,",model.root.n,q[0],q[1],q[2],model.root.loss).unwrap();}
 let mut m=Metric::default();for ((r,z),miss) in dev.iter().zip(&zdev).zip(&missing){let v=model.predict(z);assert!(v.iter().all(|x|x.is_finite())&&v[0]<=v[1]&&v[1]<=v[2]);m.add(v[1]-r.y,*miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{:.17e},{:.17e},{miss}",r.origin,v[1],r.y).unwrap();writeln!(qp,"{t},{h},{f},{recipe},{},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",r.origin,r.y,v[0],v[1],v[2],q[0],q[1],q[2]).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 for steps in [8usize,16]{
 let recipe=format!("{block}_additive_s{steps}");attempts+=1;
 match qa::Additive::fit(&p.z,&y,steps){
 Err(e)=>writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},additive,failed,{steps},,,,,,{}",tr.len(),p.columns.len(),e.replace(',',";")).unwrap(),
 Ok(model)=>{passed+=1;let active=model.stages.iter().map(|v|v.basis).collect::<BTreeSet<_>>().len();
 writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},additive,passed,{steps},{},{active},{:.17e},{:.17e},{:.17e},",tr.len(),p.columns.len(),model.stages.len(),model.intercept,model.root_sse,model.training_sse).unwrap();
 for (i,v) in model.basis.iter().enumerate(){writeln!(basis,"{t},{h},{f},{recipe},{i},{},{},{:.17e},{:.17e}",p.columns[v.feature].name,qa::KINDS[v.kind],v.mean,v.scale).unwrap();}
 for (i,v) in model.stages.iter().enumerate(){writeln!(stages,"{t},{h},{f},{recipe},{},{},{:.17e},{:.17e},{:.17e}",i+1,v.basis,v.increment,v.gain,v.training_sse).unwrap();}
 let mut m=Metric::default();for ((r,z),miss) in dev.iter().zip(&zdev).zip(&missing){let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,*miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{miss}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }
 }
 }
 for (recipe,m) in pooled{if m.folds==3{assert_eq!(m.n,84);m.write(&mut metrics,&t,h,"ALL",&recipe);nm+=1;}}
 }
 if audit{assert_eq!(attempts,0);}else{assert_eq!(attempts,180);if passed==180{assert_eq!(np,5040);assert_eq!(nm,240);}}
 for w in [&mut pred,&mut fits,&mut prep,&mut elig,&mut metrics,&mut qnodes,&mut qp,&mut basis,&mut stages]{w.flush().unwrap();}
 println!("C032 M04 development only attempts={attempts} passed={passed} failed={} predictions={np} metrics={nm}; no assessment outcome read",attempts-passed);
}
