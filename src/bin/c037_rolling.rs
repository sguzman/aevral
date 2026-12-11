//! C037 M02 rolling-window driver; execution requires a separately frozen support grid.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform,RidgeSystem};
#[path="../inflation/forest.rs"] mod forest;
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
fn month(s:&str)->usize{s[..4].parse::<usize>().unwrap()*12+s[5..7].parse::<usize>().unwrap()-1}
fn main(){
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==6||a.len()==7,"usage: preassessment.csv origin-features.csv feature-blocks.csv output locked-grid.csv [--audit-only]");let audit=a.len()==7; if audit{assert_eq!(a[6],"--audit-only");}
 let out=PathBuf::from(&a[4]);fs::create_dir_all(&out).unwrap();
 let mut locked=BTreeMap::new();let mut gl=lines(Path::new(&a[5]));assert_eq!(gl.next().unwrap(),"target,horizon,fold,window,block,n_train,n_dev");
 for l in gl{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),7);assert!(TARGETS.contains(&r[0]));let h:usize=r[1].parse().unwrap();let w:usize=r[3].parse().unwrap();assert!([1,3,6,12,24].contains(&h)&&[60,120].contains(&w)&&["D1","D2","D3"].contains(&r[2])&&["cpi","expanded"].contains(&r[4]));let nt:usize=r[5].parse().unwrap();let nd:usize=r[6].parse().unwrap();assert!(nt>=24);assert!(locked.insert((r[0].to_owned(),h,r[2].to_owned(),w,r[4].to_owned()),(nt,nd)).is_none());}
 let expected=locked.len()*2;assert!(expected>0&&expected<=240);let mut seen=BTreeSet::new();let mut flags=BTreeMap::new();let mut fl=lines(Path::new(&a[3]));assert_eq!(fl.next().unwrap(),"feature,observation_frequency");
 for l in fl{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),2);assert!(["M","Q"].contains(&r[1]));assert!(flags.insert(r[0].to_owned(),r[1].to_owned()).is_none());}
 assert_eq!(flags.len(),860);
 let mut pf=lines(Path::new(&a[2]));let head=pf.next().unwrap();let columns=head.split(',').collect::<Vec<_>>();assert_eq!(columns.len(),879);assert_eq!(columns[0],"origin_et_month");
 let mut names=(2..14).map(|j|format!("lag{j}")).collect::<Vec<_>>();
 let mut selected=vec![];let mut monthly=vec![];let mut quarterly=vec![];
 for (j,&name) in columns.iter().enumerate().skip(1){if let Some(f)=flags.get(name){let i=names.len();names.push(name.to_owned());selected.push(j);if f=="M"{monthly.push(i)}else{quarterly.push(i)}}else{assert!(name.starts_with("PCPI__")||name.starts_with("PCPIX__"));}}
 assert_eq!((names.len(),monthly.len(),quarterly.len()),(872,328,532));let mut panel=BTreeMap::new();
 for l in pf{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),879);let row=selected.iter().map(|j|num(r[*j])).collect::<Vec<_>>();assert!(panel.insert(r[0].to_owned(),row).is_none());}assert_eq!(panel.len(),322);
 assert!(names[862..].iter().all(|n|n.starts_with("PPPI__")||n.starts_with("PPPIX__")));let mut groups:BTreeMap<(String,usize),Vec<Row>>=BTreeMap::new();let mut keys=BTreeSet::new();let mut pre=lines(Path::new(&a[1]));let h=pre.next().unwrap();
 assert_eq!(h,format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|j|format!("lag{j}")).collect::<Vec<_>>().join(",")));
 for l in pre{let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),47);assert!(TARGETS.contains(&r[0]));assert!(["train","development","gap"].contains(&r[7]));assert!(r[5]<="2021-01-01");
 let h:usize=r[3].parse().unwrap();assert!([1,3,6,12,24].contains(&h));assert!(keys.insert((r[0].to_owned(),h,r[2].to_owned())));
 let mut x=r[10..22].iter().map(|s|num(s)).collect::<Vec<_>>();x.extend_from_slice(panel.get(r[2]).expect("panel origin"));assert_eq!(x.len(),872);
 groups.entry((r[0].into(),h)).or_default().push(Row{origin:r[2].into(),available:r[5].into(),partition:r[7].into(),fold:r[8].into(),x,y:num(r[46]).unwrap()});}
 assert_eq!(keys.len(),2428);assert_eq!(groups.len(),10);
 let blocks=vec![("cpi",(0..12).collect::<Vec<_>>()),("expanded",(0..872).collect())];
 let mut pred=output(&out,"development-predictions.csv","target,horizon,fold,recipe,origin,prediction_pp,actual_pp,missing_features");
 let mut fits=output(&out,"fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,seed,trees,mtry,depth_limit,leaf_min,n_nodes,n_leaves,max_depth,error");
 let mut ridge_fits=output(&out,"ridge-fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,intercept,normal_residual,error");
 let mut coeff=output(&out,"coefficients.csv","target,horizon,fold,recipe,feature,weight");
 let mut prep=output(&out,"preprocessing.csv","target,horizon,fold,block,feature,status,finite,mean,scale");
 let mut elig=output(&out,"eligibility.csv","target,horizon,fold,block,n_train,n_dev,candidate,kept,coverage_dropped,constant_dropped,duplicate_dropped");
 let mut metrics=output(&out,"development-metrics.csv","target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features");
 let mut nodes=output(&out,"nodes.csv","target,horizon,fold,recipe,tree,node,parent,depth,n,mean,sse,feature,threshold,gain,left,right");
 let mut draws=output(&out,"draws.csv","target,horizon,fold,recipe,tree,tree_seed,train_row_indices");
 let mut candidates=output(&out,"candidates.csv","target,horizon,fold,recipe,tree,node,feature,random_threshold");
 let(mut attempts,mut passed,mut np,mut nm)=(0,0,0,0);
 for ((t,h),mut rows) in groups{rows.sort_by(|a,b|a.origin.cmp(&b.origin));let mut pooled:BTreeMap<String,Metric>=BTreeMap::new();
 for (f,cut,nbase,nd) in [("D1","2012-01-01",144,36),("D2","2015-01-01",180,24),("D3","2017-01-01",204,24)]{
 let dev=rows.iter().filter(|r|r.partition=="development"&&r.fold==f).collect::<Vec<_>>();assert_eq!(dev.len(),nd);assert_eq!(rows.iter().filter(|r|r.origin.as_str()<&cut[..7]&&r.available.as_str()<=cut&&r.partition!="gap").count(),nbase-h);
 for window in [60usize,120]{let tr=rows.iter().filter(|r|r.origin.as_str()<&cut[..7]&&r.available.as_str()<=cut&&r.partition!="gap"&&month(&r.origin)>=month(cut)-window).collect::<Vec<_>>();
 let x=tr.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let y=tr.iter().map(|r|r.y).collect::<Vec<_>>(); for (base,indices) in &blocks{
 let key=(t.clone(),h,f.to_owned(),window,(*base).to_owned());let Some(&(nt,ndev))=locked.get(&key) else{continue};assert_eq!((tr.len(),dev.len()),(nt,ndev));assert!(seen.insert(key));let block=format!("{base}_w{window}");
 let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());assert_eq!(p.decisions.len(),indices.len());
 let c=p.decisions.iter().filter(|r|r.1=="coverage").count();let k=p.decisions.iter().filter(|r|r.1=="constant").count();let d=p.decisions.iter().filter(|r|r.1=="duplicate").count();
 assert_eq!(c+k+d+p.columns.len(),indices.len());
 writeln!(elig,"{t},{h},{f},{block},{},{},{},{},{c},{k},{d}",tr.len(),dev.len(),indices.len(),p.columns.len()).unwrap();
 let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();
 for (name,status,finite) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},,").unwrap()}}
 let zdev=dev.iter().map(|r|transform(&r.x,&p.columns)).collect::<Vec<_>>();
 let missing=dev.iter().map(|r|p.columns.iter().filter(|c|r.x[c.index].is_none()).count()).collect::<Vec<_>>();
 if audit{continue;}
 let system=RidgeSystem::new(&p.z,&y).expect("valid system");let solver=if system.dual{"dual"}else{"primal"};
 for (lambda,tag) in [(10.0,"10")]{
 let recipe=format!("{block}_ridge{tag}");attempts+=1;match system.fit(lambda){
 Err(e)=>writeln!(ridge_fits,"{t},{h},{f},{recipe},{cut},{},{},{solver},failed,,,{}",tr.len(),p.columns.len(),e.replace(',',";")).unwrap(),
 Ok(model)=>{passed+=1;writeln!(ridge_fits,"{t},{h},{f},{recipe},{cut},{},{},{solver},passed,{:.17},{:.17},",tr.len(),p.columns.len(),model.intercept,model.residual).unwrap();
 for (c,w) in p.columns.iter().zip(&model.weights){writeln!(coeff,"{t},{h},{f},{recipe},{},{w:.17}",c.name).unwrap();}
 let mut m=Metric::default();for ((r,z),miss) in dev.iter().zip(&zdev).zip(&missing){let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,*miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{miss}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }
 for (extra,kind) in [(true,"et")]{for seed in [42u64]{
 let recipe=format!("{block}_{kind}_s{seed}");attempts+=1;
 match forest::Forest::fit(&p.z,&y,extra,seed){
 Err(e)=>{let mut row=vec![t.clone(),h.to_string(),f.into(),recipe,cut.into(),tr.len().to_string(),p.columns.len().to_string(),"forest".into(),"failed".into(),seed.to_string()];row.extend((0..7).map(|_|String::new()));row.push(e.replace(',',";"));writeln!(fits,"{}",row.join(",")).unwrap();},
 Ok(model)=>{passed+=1;let nn=model.trees.iter().map(|v|v.nodes.len()).sum::<usize>();let nl=model.trees.iter().map(|v|v.nodes.iter().filter(|n|n.split.is_none()).count()).sum::<usize>();let md=model.trees.iter().flat_map(|v|v.nodes.iter()).map(|v|v.depth).max().unwrap();
 writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{},forest,passed,{seed},{},{},3,12,{nn},{nl},{md},",tr.len(),p.columns.len(),model.trees.len(),model.mtry).unwrap();
 for (ti,tree) in model.trees.iter().enumerate(){
 let drawstr=tree.draws.iter().map(|v|v.to_string()).collect::<Vec<_>>().join(";");
 writeln!(draws,"{t},{h},{f},{recipe},{ti},{},{drawstr}",tree.seed).unwrap();
 for c in &tree.candidates{let th=c.threshold.map(|v|format!("{v:.17e}")).unwrap_or_default();writeln!(candidates,"{t},{h},{f},{recipe},{ti},{},{},{th}",c.node,p.columns[c.feature].name).unwrap();}
 for (i,node) in tree.nodes.iter().enumerate(){let parent=node.parent.map(|v|v.to_string()).unwrap_or_default();let prefix=format!("{t},{h},{f},{recipe},{ti},{i},{parent},{},{},{:.17e},{:.17e}",node.depth,node.n,node.mean,node.sse);if let Some(v)=&node.split{writeln!(nodes,"{prefix},{},{:.17e},{:.17e},{},{}",p.columns[v.feature].name,v.threshold,v.gain,v.left,v.right).unwrap();}else{writeln!(nodes,"{prefix},,,,,").unwrap();}}
 }
 let mut m=Metric::default();for ((r,z),miss) in dev.iter().zip(&zdev).zip(&missing){let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,*miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{miss}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }}
 }
 }
 }
 for (recipe,m) in pooled{if m.folds==3{assert_eq!(m.n,84);m.write(&mut metrics,&t,h,"ALL",&recipe);nm+=1;}}
 }
 assert_eq!(seen.len(),locked.len());if audit{assert_eq!(attempts,0);}else{assert_eq!(attempts,expected);assert_eq!(passed,expected);assert_eq!(np,locked.values().map(|(_,n)|n*2).sum::<usize>());}
 for w in [&mut pred,&mut fits,&mut prep,&mut elig,&mut metrics,&mut nodes,&mut draws,&mut candidates,&mut ridge_fits,&mut coeff]{w.flush().unwrap();}
 println!("C037 M02 development only attempts={attempts} passed={passed} failed={} predictions={np} metrics={nm}; no assessment outcome read",attempts-passed);
}
