//! C037 M03 causal inner calibration predictions; requires separately locked grid.
#[path="../inflation/regularized.rs"] mod regularized;
use regularized::{prepare,transform,RidgeSystem};
use std::{collections::{BTreeMap,BTreeSet},env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::Path};
const TARGETS:[&str;2]=["PCPI_SA_FIRST_VINTAGE_MOM","PCPIX_SA_FIRST_VINTAGE_MOM"];
struct Row{origin:String,available:String,partition:String,fold:String,x:Vec<Option<f64>>,y:f64}
fn lines(p:&Path)->impl Iterator<Item=String>{BufReader::new(File::open(p).unwrap()).lines().map(|l|l.unwrap())}
fn number(s:&str)->Option<f64>{if s.is_empty(){None}else{let x:f64=s.parse().unwrap();assert!(x.is_finite());Some(x)}}
fn month(s:&str)->usize{s[..4].parse::<usize>().unwrap()*12+s[5..7].parse::<usize>().unwrap()-1}
fn out(p:&Path,n:&str,h:&str)->BufWriter<File>{let mut w=BufWriter::new(File::create(p.join(n)).unwrap());writeln!(w,"{h}").unwrap();w}
fn main(){
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==4||a.len()==5,"usage: preassessment.csv locked-calibration-grid.csv output [--audit-only]");let audit=a.len()==5;if audit{assert_eq!(a[4],"--audit-only");}
 let path=Path::new(&a[3]);fs::create_dir_all(path).unwrap();
 let names=(2..14).map(|i|format!("lag{i}")).collect::<Vec<_>>();let indices=(0..12).collect::<Vec<_>>();
 let mut groups:BTreeMap<(String,usize),Vec<Row>>=BTreeMap::new();let mut keys=BTreeSet::new();let mut l=lines(Path::new(&a[1]));
 assert_eq!(l.next().unwrap(),format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|j|format!("lag{j}")).collect::<Vec<_>>().join(",")));
 for line in l{let r=line.split(',').collect::<Vec<_>>();assert_eq!(r.len(),47);assert!(TARGETS.contains(&r[0])&&["train","development","gap"].contains(&r[7])&&r[5]<="2021-01-01");
 let h:usize=r[3].parse().unwrap();assert!([1,3,6,12,24].contains(&h));assert!(keys.insert((r[0].to_owned(),h,r[2].to_owned())));
 groups.entry((r[0].into(),h)).or_default().push(Row{origin:r[2].into(),available:r[5].into(),partition:r[7].into(),fold:r[8].into(),x:r[10..22].iter().map(|v|number(v)).collect(),y:number(r[46]).unwrap()});}
 assert_eq!(keys.len(),2428);assert_eq!(groups.len(),10);for v in groups.values_mut(){v.sort_by(|a,b|a.origin.cmp(&b.origin));}
 let mut grid=lines(Path::new(&a[2]));assert_eq!(grid.next().unwrap(),"target,horizon,fold,stage,outer_cutoff,cutoff,end,n_train,n_eval");
 let mut seen=BTreeSet::new();let mut cal_seen=BTreeSet::new();let mut support=BTreeMap::new();let mut outer_seen=BTreeSet::new();
 let mut prep=out(path,"preprocessing.csv","target,horizon,fold,stage,cutoff,feature,status,finite,mean,scale");
 let mut fits=out(path,"fits.csv","target,horizon,fold,stage,cutoff,n_train,n_eval,n_features,intercept,kkt_residual");
 let mut coeff=out(path,"coefficients.csv","target,horizon,fold,stage,cutoff,feature,weight");
 let mut pred=out(path,"point-predictions.csv","target,horizon,fold,stage,cutoff,origin,available,recipe,prediction_pp,actual_pp");
 let mut roster=out(path,"support.csv","target,horizon,fold,stage,cutoff,origin,available,role");
 let(mut attempts,mut predictions)=(0usize,0usize);
 for line in grid{let r=line.split(',').collect::<Vec<_>>();assert_eq!(r.len(),9);let t=r[0];let h:usize=r[1].parse().unwrap();let f=r[2];let stage=r[3];let outer=r[4];let cut=r[5];let end=r[6];
 let (oc,nd)=match f{"D1"=>("2012-01-01",36),"D2"=>("2015-01-01",24),"D3"=>("2017-01-01",24),_=>panic!("invalid fold")};assert_eq!(outer,oc);
 assert!(seen.insert((t.to_owned(),h,f.to_owned(),stage.to_owned(),cut.to_owned())));assert!(seen.len()<=180);
 let g=&groups[&(t.to_owned(),h)];let tr=g.iter().filter(|x|x.partition!="gap"&&x.origin.as_str()<&cut[..7]&&x.available.as_str()<=cut).collect::<Vec<_>>();
 let group=(t.to_owned(),h,f.to_owned());
 let ev=if stage=="inner"{assert!([12,24,36,48,60].contains(&(month(outer)-month(cut))));assert_eq!(month(end),month(cut)+12);
 let v=g.iter().filter(|x|x.partition!="gap"&&x.origin.as_str()>=&cut[..7]&&x.origin.as_str()<&end[..7]&&x.available.as_str()<=outer).collect::<Vec<_>>();
 for x in &v{assert!(cal_seen.insert((group.clone(),x.origin.clone())));}*support.entry(group.clone()).or_insert(0usize)+=v.len();v
 }else{assert_eq!(stage,"outer");assert_eq!(cut,outer);assert!(end.is_empty());assert!(outer_seen.insert(group.clone()));let v=g.iter().filter(|x|x.partition=="development"&&x.fold==f).collect::<Vec<_>>();assert_eq!(v.len(),nd);v};
 assert_eq!(tr.len(),r[7].parse::<usize>().unwrap());assert_eq!(ev.len(),r[8].parse::<usize>().unwrap());assert!(tr.len()>=24&&!ev.is_empty());
 for (v,role) in [(&tr,"train"),(&ev,"eval")]{for x in v{writeln!(roster,"{t},{h},{f},{stage},{cut},{},{},{role}",x.origin,x.available).unwrap();}}
 let x=tr.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let y=tr.iter().map(|r|r.y).collect::<Vec<_>>();let p=prepare(&x,&names,&indices).expect("preprocess");assert!(!p.columns.is_empty());
 let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();
 for (name,status,finite) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{stage},{cut},{name},{status},{finite},{:.17e},{:.17e}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{stage},{cut},{name},{status},{finite},,").unwrap()}}
 if audit{continue;}
 let model=RidgeSystem::new(&p.z,&y).unwrap().fit(10.).unwrap();attempts+=1;
 writeln!(fits,"{t},{h},{f},{stage},{cut},{},{},{},{:.17e},{:.17e}",tr.len(),ev.len(),p.columns.len(),model.intercept,model.residual).unwrap();
 for (c,w) in p.columns.iter().zip(&model.weights){writeln!(coeff,"{t},{h},{f},{stage},{cut},{},{w:.17e}",c.name).unwrap();}
 for r in ev{let ridge=model.predict(&transform(&r.x,&p.columns));assert!(ridge.is_finite());
 // Fixed zero-change point forecast is a genuinely unfitted comparator.
 for (recipe,point) in [("cpi_ridge10",ridge),("zero",0.)]{writeln!(pred,"{t},{h},{f},{stage},{cut},{},{},{recipe},{point:.17e},{:.17e}",r.origin,r.available,r.y).unwrap();predictions+=1;}}
 }
 assert!(!outer_seen.is_empty());assert_eq!(outer_seen,support.keys().cloned().collect());assert!(support.values().all(|n|*n>=24));assert_eq!(attempts,if audit{0}else{seen.len()});
 for w in [&mut prep,&mut fits,&mut coeff,&mut pred,&mut roster]{w.flush().unwrap();}
 println!("PASS grid_groups={} calibration_keys={} outer_groups={} ridge_attempts={attempts} point_predictions={predictions}; no assessment outcome read",seen.len(),cal_seen.len(),outer_seen.len());
}
