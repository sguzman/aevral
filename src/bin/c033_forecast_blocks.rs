//! C033 M04 compact neural forecast blocks, state-space and mixer.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform};
#[path="../inflation/forecast_blocks.rs"] mod forecast_blocks;
#[path="../inflation/pca.rs"] mod pca;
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
 let mut fits=output(&out,"fits.csv","target,horizon,fold,recipe,cutoff,n_train,n_features,solver,status,width,seed,parameters,epochs,target_mean,target_scale,initial_objective,final_objective,sequence_dim,train_tokens,dev_tokens,error");
 let mut prep=output(&out,"preprocessing.csv","target,horizon,fold,block,feature,status,finite,mean,scale");
 let mut elig=output(&out,"eligibility.csv","target,horizon,fold,block,n_train,n_dev,candidate,kept,coverage_dropped,constant_dropped,duplicate_dropped");
 let mut metrics=output(&out,"development-metrics.csv","target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features");
 let mut weights=output(&out,"weights.csv","target,horizon,fold,recipe,index,value");
 let mut history=output(&out,"history.csv","target,horizon,fold,recipe,epoch,mse,objective,grad_norm");
 let mut windows=output(&out,"windows.csv","target,horizon,fold,block,partition,origin,start,length,missing_features");
 let mut tokens=output(&out,"tokens.csv","target,horizon,fold,block,origin,lag2,factor1,factor2,factor3,missing_features");
 let mut scaling=output(&out,"lag-scaling.csv","target,horizon,fold,mean,scale");
 let mut loads=output(&out,"loadings.csv","target,horizon,fold,component,feature,loading,eigenvalue");
 let(mut attempts,mut passed,mut np,mut nm)=(0,0,0,0);
 for ((t,h),mut rows) in groups{rows.sort_by(|a,b|a.origin.cmp(&b.origin));let mut pooled:BTreeMap<String,Metric>=BTreeMap::new();
 for (f,cut,nbase,nd) in [("D1","2012-01-01",144,36),("D2","2015-01-01",180,24),("D3","2017-01-01",204,24)]{
 let tr=rows.iter().filter(|r|r.origin.as_str()<&cut[..7]&&r.available.as_str()<=cut&&r.partition!="gap").collect::<Vec<_>>();
 let dev=rows.iter().filter(|r|r.partition=="development"&&r.fold==f).collect::<Vec<_>>();assert_eq!(tr.len(),nbase-h);assert_eq!(dev.len(),nd);
 let x=tr.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let y=tr.iter().map(|r|r.y).collect::<Vec<_>>(); let lag=tr.iter().map(|r|r.x[0].expect("lag2")).collect::<Vec<_>>();let mu=lag.iter().sum::<f64>()/lag.len()as f64;let sd=(lag.iter().map(|v|(v-mu).powi(2)).sum::<f64>()/lag.len()as f64).sqrt();assert!(sd.is_finite()&&sd>1e-12);if !audit{writeln!(scaling,"{t},{h},{f},{mu:.17e},{sd:.17e}").unwrap();}assert!(rows.windows(2).all(|w|month(&w[1].origin)==month(&w[0].origin)+1));for (block,indices) in &blocks{
 let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());assert_eq!(p.decisions.len(),indices.len());
 let c=p.decisions.iter().filter(|r|r.1=="coverage").count();let k=p.decisions.iter().filter(|r|r.1=="constant").count();let d=p.decisions.iter().filter(|r|r.1=="duplicate").count();
 assert_eq!(c+k+d+p.columns.len(),indices.len());
 writeln!(elig,"{t},{h},{f},{block},{},{},{},{},{c},{k},{d}",tr.len(),dev.len(),indices.len(),p.columns.len()).unwrap();
 let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();
 for (name,status,finite) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{block},{name},{status},{finite},,").unwrap()}}
 if audit||!["cpi","quarterly"].contains(block){continue;}
 let augmented=*block=="quarterly";let seq_block=if augmented{"factor"}else{"cpi"};let dim=if augmented{4}else{1};
 let pc=if augmented{Some(pca::fit(&p.z,3))}else{None};
 let data=(||->Result<(Vec<Vec<Vec<f64>>>,Vec<Vec<Vec<f64>>>,Vec<usize>,usize,usize),String>{
 if let Some(v)=&pc{let v=v.as_ref().map_err(|e|e.clone())?;for (i,l) in v.loadings.iter().enumerate(){for (c,w) in p.columns.iter().zip(l){writeln!(loads,"{t},{h},{f},{},{},{w:.17e},{:.17e}",i+1,c.name,v.eigenvalues[i]).unwrap();}}}
 let last=&dev.last().unwrap().origin;let mut input=vec![];let mut masks=vec![];
 for r in rows.iter().take_while(|r|&r.origin<=last){
 let mut z=vec![(r.x[0].expect("known lag2")-mu)/sd];let mut missing=0;
 if let Some(v)=&pc{let v=v.as_ref().map_err(|e|e.clone())?;missing=p.columns.iter().filter(|c|r.x[c.index].is_none()).count();z.extend(v.project(&transform(&r.x,&p.columns),3));}
 if augmented{writeln!(tokens,"{t},{h},{f},{seq_block},{},{:.17e},{:.17e},{:.17e},{:.17e},{missing}",r.origin,z[0],z[1],z[2],z[3]).unwrap();}else{writeln!(tokens,"{t},{h},{f},{seq_block},{},{:.17e},,,,{missing}",r.origin,z[0]).unwrap();}
 input.push(z);masks.push(missing);
 }
 let mut window=|r:&Row,partition:&str|{let end=rows.binary_search_by(|v|v.origin.cmp(&r.origin)).unwrap();let start=end.saturating_sub(11);let count=masks[start..=end].iter().sum::<usize>();writeln!(windows,"{t},{h},{f},{seq_block},{partition},{},{},{},{count}",r.origin,rows[start].origin,end-start+1).unwrap();(input[start..=end].to_vec(),count)};
 let train=tr.iter().map(|r|window(r,"train").0).collect::<Vec<_>>();
 let test=dev.iter().map(|r|window(r,"development")).collect::<Vec<_>>();
 let missing=test.iter().map(|v|v.1).collect::<Vec<_>>();let test=test.into_iter().map(|v|v.0).collect::<Vec<_>>();
 let train_tokens=train.iter().map(Vec::len).sum::<usize>();let dev_tokens=test.iter().map(Vec::len).sum::<usize>();assert_eq!(dev_tokens,12*dev.len());
 Ok((train,test,missing,train_tokens,dev_tokens))
 })();
 let width=4;
 for (kind,tag) in [(forecast_blocks::Kind::Blocks,"blocks"),(forecast_blocks::Kind::Ssm,"ssm"),(forecast_blocks::Kind::Mixer,"mixer")]{for seed in [42u64,137]{
 let recipe=format!("{seq_block}_{tag}_h4_s{seed}");attempts+=1;
 let result=data.as_ref().map_err(|e|e.clone()).and_then(|(train,_,_,_,_)|forecast_blocks::Model::fit(kind,train,&y,width,seed));
 match result{
 Err(e)=>{let mut row=vec![t.clone(),h.to_string(),f.into(),recipe,cut.into(),tr.len().to_string(),dim.to_string(),"forecast_blocks".into(),"failed".into(),width.to_string(),seed.to_string()];row.extend((0..9).map(|_|String::new()));row.push(e.replace(',',";"));writeln!(fits,"{}",row.join(",")).unwrap();},
 Ok((model,epochs))=>{passed+=1;let (_,test,missing,nt,nd)=data.as_ref().unwrap();assert_eq!(epochs.len(),65);
 writeln!(fits,"{t},{h},{f},{recipe},{cut},{},{dim},forecast_blocks,passed,{width},{seed},{},64,{:.17e},{:.17e},{:.17e},{:.17e},{dim},{nt},{nd},",tr.len(),model.w.len(),model.mean,model.scale,epochs[0].objective,epochs[64].objective).unwrap();
 for (i,v) in model.w.iter().enumerate(){writeln!(weights,"{t},{h},{f},{recipe},{i},{v:.17e}").unwrap();}
 for (i,e) in epochs.iter().enumerate(){writeln!(history,"{t},{h},{f},{recipe},{i},{:.17e},{:.17e},{:.17e}",e.mse,e.objective,e.grad_norm).unwrap();}
 let mut m=Metric::default();for ((r,z),miss) in dev.iter().zip(test).zip(missing){let v=model.predict(z);assert!(v.is_finite());m.add(v-r.y,*miss);np+=1;writeln!(pred,"{t},{h},{f},{recipe},{},{v:.17e},{:.17e},{miss}",r.origin,r.y).unwrap();}
 m.write(&mut metrics,&t,h,f,&recipe);nm+=1;pooled.entry(recipe).or_default().merge(&m);}
 }
 }}
 }
 }
 for (recipe,m) in pooled{if m.folds==3{assert_eq!(m.n,84);m.write(&mut metrics,&t,h,"ALL",&recipe);nm+=1;}}
 }
 if audit{assert_eq!(attempts,0);}else{assert_eq!(attempts,360);if passed==360{assert_eq!(np,10080);assert_eq!(nm,480);}}
 for w in [&mut pred,&mut fits,&mut prep,&mut elig,&mut metrics,&mut weights,&mut history,&mut windows,&mut tokens,&mut scaling,&mut loads]{w.flush().unwrap();}
 println!("C033 M04 development only attempts={attempts} passed={passed} failed={} predictions={np} metrics={nm}; no assessment outcome read",attempts-passed);
}
