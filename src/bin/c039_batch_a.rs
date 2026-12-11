//! C039 batch A: exact classical references, ridge and forest prediction only.
#[path="../inflation/classical.rs"] mod classical;
#[path="../inflation/regularized.rs"] mod regularized;
#[path="../inflation/forest.rs"] mod forest;
use regularized::{prepare,transform,RidgeSystem};
use std::{collections::{BTreeMap,BTreeSet},env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::{Path,PathBuf}};
const CUTOFF:&str="2021-01-01";
const HEADER:&str="target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first";
fn mi(s:&str)->i32{let y:i32=s[..4].parse().unwrap();let m:i32=s[5..7].parse().unwrap();assert!((1..=12).contains(&m));12*y+m-1}
fn series(t:&str)->&str{match t{"PCPI_SA_FIRST_VINTAGE_MOM"=>"PCPI","PCPIX_SA_FIRST_VINTAGE_MOM"=>"PCPIX",_=>panic!("invalid target")}}
fn serial(v:&[f64])->String{v.iter().map(|x|format!("{x:.17}")).collect::<Vec<_>>().join(";")}
fn rows(path:&Path,header:&str,mut f:impl FnMut(&[&str])){
    let mut lines=BufReader::new(File::open(path).unwrap()).lines();assert_eq!(lines.next().unwrap().unwrap(),header);
    let n=header.split(',').count();for l in lines{let l=l.unwrap();assert!(!l.contains('"'));let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),n);f(&r);}
}
#[derive(Clone)]struct Row{target:String,h:usize,origin:String,available:String,x:Vec<Option<f64>>,y:Option<f64>}
fn read_features(path:&Path,training:bool)->Vec<Row>{
    let header=format!("{HEADER},{}{}",(2..38).map(|i|format!("lag{i}")).collect::<Vec<_>>().join(","),if training{",actual_pp"}else{""});
    let mut out=vec![];let mut seen=BTreeSet::new();
    rows(path,&header,|r|{
        series(r[0]);let h:usize=r[3].parse().unwrap();assert!([1,3,6,12,24].contains(&h));let o=mi(r[2]);
        assert_eq!(mi(r[4]),o+h as i32-1);assert_eq!(mi(r[5]),mi(r[4])+2);assert_eq!(mi(r[6]),o-1);
        if training{assert!(r[2]<"2021-01"&&r[5]<=CUTOFF&&["train","development","gap"].contains(&r[7]));}else{assert!(r[2]>="2021-01"&&r[7]=="assessment");}
        let x=r[10..46].iter().map(|s|if s.is_empty(){None}else{let v:f64=s.parse().unwrap();assert!(v.is_finite());Some(v)}).collect::<Vec<_>>();
        assert_eq!(x.iter().take(12).map(|v|if v.is_some(){'1'}else{'0'}).collect::<String>(),r[9]);
        let y=if training{let v:f64=r[46].parse().unwrap();assert!(v.is_finite());Some(v)}else{None};
        assert!(seen.insert((r[0].to_owned(),h,r[2].to_owned())));
        out.push(Row{target:r[0].into(),h,origin:r[2].into(),available:r[5].into(),x,y});
    });out
}
fn out(p:&Path,n:&str,h:&str)->BufWriter<File>{let mut w=BufWriter::new(File::create(p.join(n)).unwrap());writeln!(w,"{h}").unwrap();w}
fn main(){
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==8||a.len()==9,"train assessment panel flags roster output batch [--audit-only]");let audit=a.len()==9;if audit{assert_eq!(a[8],"--audit-only");}assert_eq!(a[7],"A");
 let output=PathBuf::from(&a[6]);fs::create_dir_all(&output).unwrap();
 let mut train=read_features(Path::new(&a[1]),true);let mut assess=read_features(Path::new(&a[2]),false);assert_eq!((train.len(),assess.len()),(2428,598));
 let mut flags=BTreeMap::new();rows(Path::new(&a[4]),"feature,observation_frequency",|r|{assert!(flags.insert(r[0].to_owned(),r[1].to_owned()).is_none());});assert_eq!(flags.len(),860);
 let mut names=(2..14).map(|i|format!("lag{i}")).collect::<Vec<_>>();
 let mut monthly=vec![];let mut quarterly=vec![];let mut ppi=vec![];let mut original=vec![];
 let mut panel=BTreeMap::new();let mut lines=BufReader::new(File::open(&a[3]).unwrap()).lines();let header=lines.next().unwrap().unwrap();let cols=header.split(',').collect::<Vec<_>>();assert_eq!(cols.len(),879);
 let mut ix=vec![];
 for (j,name) in cols.iter().enumerate().skip(1){if let Some(f)=flags.get(*name){let i=names.len();names.push((*name).into());ix.push(j);if name.starts_with("PPPI__")||name.starts_with("PPPIX__"){ppi.push(i);}else{original.push(i);if f=="M"{monthly.push(i)}else{assert_eq!(f,"Q");quarterly.push(i);}}}}
 assert_eq!((names.len(),original.len(),monthly.len(),quarterly.len(),ppi.len()),(872,850,318,532,10));
 for l in lines{let l=l.unwrap();let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),879);let v=ix.iter().map(|j|if r[*j].is_empty(){None}else{let v:f64=r[*j].parse().unwrap();assert!(v.is_finite());Some(v)}).collect::<Vec<_>>();assert!(panel.insert(r[0].to_owned(),v).is_none());}assert_eq!(panel.len(),322);
 for row in train.iter_mut().chain(assess.iter_mut()){row.x.truncate(12);row.x.extend_from_slice(&panel[&row.origin]);}
 let cpi=(0..12).collect::<Vec<_>>();let mut combined=cpi.clone();combined.extend(&original);let mut cpippi=cpi.clone();cpippi.extend(&ppi);let expanded=(0..872).collect::<Vec<_>>();
 let blocks=BTreeMap::from([("cpi",cpi),("monthly",monthly),("quarterly",quarterly),("macro",original),("combined",combined),("cpi_ppi",cpippi),("expanded",expanded)]);
 let mut pred=out(&output,"assessment-predictions.csv","target,horizon,origin_et_month,family,recipe,prediction_pp,provenance");
 let mut fit=out(&output,"fits.csv","target,horizon,family,recipe,cutoff,n_train,n_features,solver,status,intercept,normal_residual,error");
 let mut prep=out(&output,"preprocessing.csv","target,horizon,family,recipe,feature,status,finite,mean,scale");
 let mut support=out(&output,"support.csv","target,horizon,family,recipe,role,origin,available");
 let mut coef=out(&output,"coefficients.csv","target,horizon,family,recipe,feature,weight");
 let mut nodes=out(&output,"nodes.csv","target,horizon,family,recipe,tree,node,parent,depth,n,mean,sse,feature,threshold,gain,left,right");
 let mut draws=out(&output,"draws.csv","target,horizon,family,recipe,tree,tree_seed,train_row_indices");
 let mut candidates=out(&output,"candidates.csv","target,horizon,family,recipe,tree,node,feature,random_threshold");
 let mut grid=out(&output,"eligibility.csv","target,horizon,family,recipe,n_train,n_eval,candidate,kept,status");
 let(mut attempts,mut passed,mut np,mut groups)=(0,0,0,0);
 rows(Path::new(&a[5]),"target,horizon,family,recipe,lock_reason,execution_route",|r|{
  let (t,h,f,recipe)=(r[0],r[1].parse::<usize>().unwrap(),r[2],r[3]);
  if !["m01","p01","r01","t02"].contains(&f){return;}assert_eq!(r[5],"new_fixed_cutoff_fit");groups+=1;
  let mut tr=train.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();let mut av=assess.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();tr.sort_by(|a,b|a.origin.cmp(&b.origin));av.sort_by(|a,b|a.origin.cmp(&b.origin));
  assert_eq!(tr.len(),match h{1=>251,3=>249,6=>246,12=>240,24=>228,_=>panic!()});assert_eq!(av.len(),match h{1=>68,3=>66,6=>63,12=>57,24=>45,_=>panic!()});
  let (base,algorithm)=if recipe=="intercept"{("","intercept")}else if let Some((b,k))=recipe.rsplit_once("_ridge"){(b,k)}else{let (b,k)=recipe.rsplit_once("_s").unwrap();let (b,kind)=b.rsplit_once('_').unwrap();assert!(["et","rf"].contains(&kind));(b,if kind=="et"{if k=="42"{"et42"}else{assert_eq!(k,"137");"et137"}}else{if k=="42"{"rf42"}else{assert_eq!(k,"137");"rf137"}})};
  let base=if let Some((b,w))=base.rsplit_once("_w"){let w:i32=w.parse().unwrap();assert!([60,120].contains(&w));tr.retain(|x|mi(&x.origin)>=mi(CUTOFF)-w);b}else{base};
  for (role,v) in [("train",&tr),("eval",&av)]{for x in v{writeln!(support,"{t},{h},{f},{recipe},{role},{},{}",x.origin,x.available).unwrap();}}
  let y=tr.iter().map(|x|x.y.unwrap()).collect::<Vec<_>>();let nt=tr.len();assert!(nt>=24);
  if recipe=="intercept"{writeln!(grid,"{t},{h},{f},{recipe},{nt},{},0,0,eligible",av.len()).unwrap();if audit{return;}attempts+=1;passed+=1;let mu=y.iter().sum::<f64>()/nt as f64;writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},0,mean,passed,{mu:.17},0,").unwrap();for x in av{writeln!(pred,"{t},{h},{},{f},{recipe},{mu:.17e},fixed_cutoff",x.origin).unwrap();np+=1;}return;}
  let indices=&blocks[base];let x=tr.iter().map(|x|x.x.clone()).collect::<Vec<_>>();let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());assert_eq!(p.decisions.len(),indices.len());
  writeln!(grid,"{t},{h},{f},{recipe},{nt},{},{},{},eligible",av.len(),indices.len(),p.columns.len()).unwrap();
  let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();for (name,status,n) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},,").unwrap()}}
  if audit{return;}attempts+=1;let z=av.iter().map(|r|transform(&r.x,&p.columns)).collect::<Vec<_>>();
  if algorithm.starts_with("et")||algorithm.starts_with("rf"){
   let extra=algorithm.starts_with("et");let seed=algorithm[2..].parse::<u64>().unwrap();
   match forest::Forest::fit(&p.z,&y,extra,seed){Err(e)=>writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},forest,failed,,,{}",p.columns.len(),e.replace(',',";")).unwrap(),Ok(m)=>{
    passed+=1;writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},forest,passed,,,",p.columns.len()).unwrap();
    for (ti,tree) in m.trees.iter().enumerate(){let ds=tree.draws.iter().map(|x|x.to_string()).collect::<Vec<_>>().join(";");writeln!(draws,"{t},{h},{f},{recipe},{ti},{},{ds}",tree.seed).unwrap();for c in &tree.candidates{let th=c.threshold.map(|v|format!("{v:.17e}")).unwrap_or_default();writeln!(candidates,"{t},{h},{f},{recipe},{ti},{},{},{th}",c.node,p.columns[c.feature].name).unwrap();}
    for (i,n) in tree.nodes.iter().enumerate(){let parent=n.parent.map(|v|v.to_string()).unwrap_or_default();let prefix=format!("{t},{h},{f},{recipe},{ti},{i},{parent},{},{},{:.17e},{:.17e}",n.depth,n.n,n.mean,n.sse);if let Some(v)=&n.split{writeln!(nodes,"{prefix},{},{:.17e},{:.17e},{},{}",p.columns[v.feature].name,v.threshold,v.gain,v.left,v.right).unwrap()}else{writeln!(nodes,"{prefix},,,,,").unwrap()}}}
    for (r,z) in av.iter().zip(&z){let v=m.predict(z);assert!(v.is_finite());writeln!(pred,"{t},{h},{},{f},{recipe},{v:.17e},fixed_cutoff",r.origin).unwrap();np+=1;}
   }}
  }else{let lambda=match algorithm{"01"=>0.1,"10"=>10.,"100"=>100.,_=>panic!("unknown ridge")};let system=RidgeSystem::new(&p.z,&y).expect("system");let solver=if system.dual{"dual"}else{"primal"};match system.fit(lambda){Err(e)=>writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},{solver},failed,,,{}",p.columns.len(),e.replace(',',";")).unwrap(),Ok(m)=>{passed+=1;writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},{solver},passed,{:.17},{:.17},",p.columns.len(),m.intercept,m.residual).unwrap();for(c,w)in p.columns.iter().zip(&m.weights){writeln!(coef,"{t},{h},{f},{recipe},{},{w:.17e}",c.name).unwrap()}for(r,z)in av.iter().zip(&z){let v=m.predict(z);assert!(v.is_finite());writeln!(pred,"{t},{h},{},{f},{recipe},{v:.17e},fixed_cutoff",r.origin).unwrap();np+=1;}}}}
 });
 assert_eq!(groups,78);if audit{assert_eq!((attempts,np),(0,0));}else{assert_eq!(attempts,78);}
 for w in [&mut pred,&mut fit,&mut prep,&mut support,&mut coef,&mut nodes,&mut draws,&mut candidates,&mut grid]{w.flush().unwrap();}
 println!("PASS batch=A groups={groups} attempts={attempts} passed={passed} predictions={np}; no assessment outcomes read");
}
