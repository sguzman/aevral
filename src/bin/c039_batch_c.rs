//! C039 batch C: original factor and native-lag models, fixed cutoff.
#[path="../inflation/classical.rs"] mod classical;
#[path="../inflation/regularized.rs"] mod regularized;
#[path="../inflation/forest.rs"] mod forest;
#[path="../inflation/pca.rs"] mod pca;
#[path="../inflation/dynamic_factor.rs"] mod dynamic_factor;
use dynamic_factor::{Params,V,K};
#[path="../inflation/bvar.rs"] mod bvar;
#[path="../inflation/native_lags.rs"] mod native_lags;
use native_lags::{groups as lag_groups,LagDesign};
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
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==8||a.len()==9,"train assessment panel flags roster output batch [--audit-only]");let audit=a.len()==9;if audit{assert_eq!(a[8],"--audit-only");}assert_eq!(a[7],"C");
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
 let mut evidence=out(&output,"model-evidence.csv","target,horizon,family,recipe,kind,index,key,value");
 let mut grid=out(&output,"eligibility.csv","target,horizon,family,recipe,n_train,n_eval,candidate,kept,status");
 let(mut attempts,mut passed,mut np,mut groups)=(0,0,0,0);
 rows(Path::new(&a[5]),"target,horizon,family,recipe,lock_reason,execution_route",|r|{
  let (t,h,f,recipe)=(r[0],r[1].parse::<usize>().unwrap(),r[2],r[3]);
  if !["f01","f02","f03","f04"].contains(&f){return;}assert_eq!(r[5],"new_fixed_cutoff_fit");groups+=1;
  let mut tr=train.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();let mut av=assess.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();tr.sort_by(|a,b|a.origin.cmp(&b.origin));av.sort_by(|a,b|a.origin.cmp(&b.origin));
  assert_eq!(tr.len(),match h{1=>251,3=>249,6=>246,12=>240,24=>228,_=>panic!()});assert_eq!(av.len(),match h{1=>68,3=>66,6=>63,12=>57,24=>45,_=>panic!()});
  let base=if f=="f04"{"macro"}else{"quarterly"};
  let target=if t=="PCPI_SA_FIRST_VINTAGE_MOM"{0}else{1};
  // VAR has no missing-state imputation in the locked recipe. Keep the exact supported subset.
  let mut joint=BTreeMap::<String,[Option<f64>;2]>::new();
  for r in train.iter().chain(assess.iter()).filter(|r|r.h==h){let j=if r.target=="PCPI_SA_FIRST_VINTAGE_MOM"{0}else{1};joint.entry(r.origin.clone()).or_insert([None,None])[j]=r.x[0];}
  if f=="f03"{assert!(tr.iter().all(|r|joint[&r.origin].iter().all(Option::is_some)));av.retain(|r|joint[&r.origin].iter().all(Option::is_some));}
  for (role,v) in [("train",&tr),("eval",&av)]{for x in v{writeln!(support,"{t},{h},{f},{recipe},{role},{},{}",x.origin,x.available).unwrap();}}
  let y=tr.iter().map(|x|x.y.unwrap()).collect::<Vec<_>>();let nt=tr.len();assert!(nt>=24);
  let indices=&blocks[base];let x=tr.iter().map(|x|x.x.clone()).collect::<Vec<_>>();let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());assert_eq!(p.decisions.len(),indices.len());
  writeln!(grid,"{t},{h},{f},{recipe},{nt},{},{},{},eligible",av.len(),indices.len(),p.columns.len()).unwrap();
  let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();for (name,status,n) in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},,").unwrap()}}
  if audit{return;}attempts+=1;let z=av.iter().map(|r|transform(&r.x,&p.columns)).collect::<Vec<_>>();
  let result=(||->Result<Vec<f64>,String>{
   if f=="f01"{assert_eq!(recipe,"quarterly_pca3_ridge01");let pc=pca::fit(&p.z,8)?;for(i,l)in pc.loadings.iter().enumerate(){for(c,v)in p.columns.iter().zip(l){writeln!(evidence,"{t},{h},{f},{recipe},loading,{i},{},{v:.17e}",c.name).unwrap();}writeln!(evidence,"{t},{h},{f},{recipe},eigenvalue,{i},value,{:.17e}",pc.eigenvalues[i]).unwrap();}let zt=p.z.iter().map(|v|pc.project(v,3)).collect::<Vec<_>>();let m=RidgeSystem::new(&zt,&y)?.fit(0.1)?;writeln!(evidence,"{t},{h},{f},{recipe},ridge,0,intercept,{:.17e}",m.intercept).unwrap();for(i,w)in m.weights.iter().enumerate(){writeln!(evidence,"{t},{h},{f},{recipe},ridge,{i},weight,{w:.17e}").unwrap();}return Ok(z.iter().map(|v|m.predict(&pc.project(v,3))).collect());}
   if f=="f02"{
    let scale=if recipe=="quarterly_dfm3_q025"{0.25}else{assert_eq!(recipe,"quarterly_dfm3_q1");1.};
    let x=tr.iter().map(|r|p.columns.iter().map(|c|r.x[c.index].map(|v|(v-c.mean)/c.scale)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let dates=tr.iter().map(|r|mi(&r.origin)).collect::<Vec<_>>();let par=Params::estimate(&x,&dates)?;
    for j in 0..K{for (k,v) in [("a",par.a[j]),("q",par.q[j])]{writeln!(evidence,"{t},{h},{f},{recipe},transition,{j},{k},{v:.17e}").unwrap();}}
    for(i,c)in p.columns.iter().enumerate(){for j in 0..K{writeln!(evidence,"{t},{h},{f},{recipe},observation,{j},{},{:.17e}",c.name,par.h[i][j]).unwrap();}writeln!(evidence,"{t},{h},{f},{recipe},observation_r,0,{},{:.17e}",c.name,par.r[i]).unwrap();}
    let mut state=par.initial(scale)?;let mut history=BTreeMap::<String,V>::new();let mut prior=None;
    for(date,row)in &panel{if date>&av.last().unwrap().origin{break;}let m=mi(date);if let Some(old)=prior{assert_eq!(m,old+1);}prior=Some(m);let obs=p.columns.iter().map(|c|row[c.index-12].map(|v|(v-c.mean)/c.scale)).collect::<Vec<_>>();let n=par.step(&mut state,&obs,scale)?;history.insert(date.clone(),state.mean);for i in 0..K{writeln!(evidence,"{t},{h},{f},{recipe},state,{i},{date},{:.17e}",state.mean[i]).unwrap();for j in i..K{writeln!(evidence,"{t},{h},{f},{recipe},covariance,{i},{date}_{j},{:.17e}",state.cov[i][j]).unwrap();}}writeln!(evidence,"{t},{h},{f},{recipe},observed,0,{date},{n}").unwrap();}
    let hist=tr.iter().map(|r|history[&r.origin]).collect::<Vec<_>>();let n=hist.len() as f64;let means:V=std::array::from_fn(|j|hist.iter().map(|v|v[j]).sum::<f64>()/n);let scales:V=std::array::from_fn(|j|(hist.iter().map(|v|(v[j]-means[j]).powi(2)).sum::<f64>()/n).sqrt());if scales.iter().any(|v|!v.is_finite()||*v<=1e-12){return Err("constant filtered factor".into());}
    let standard=|v:&V|(0..K).map(|j|(v[j]-means[j])/scales[j]).collect::<Vec<_>>();let zt=hist.iter().map(standard).collect::<Vec<_>>();let m=RidgeSystem::new(&zt,&y)?.fit(0.1)?;writeln!(evidence,"{t},{h},{f},{recipe},ridge,0,intercept,{:.17e}",m.intercept).unwrap();for j in 0..K{for(k,v)in [("mean",means[j]),("scale",scales[j]),("weight",m.weights[j])]{writeln!(evidence,"{t},{h},{f},{recipe},ridge,{j},{k},{v:.17e}").unwrap();}}return Ok(av.iter().map(|r|m.predict(&standard(&history[&r.origin]))).collect());
   }
   if f=="f03"{let aug=recipe=="favar5_01";assert!(aug||recipe=="bvar2_1");let mut xt=tr.iter().map(|r|joint[&r.origin].iter().map(|v|v.unwrap()).collect::<Vec<_>>()).collect::<Vec<_>>();let mut xv=av.iter().map(|r|joint[&r.origin].iter().map(|v|v.unwrap()).collect::<Vec<_>>()).collect::<Vec<_>>();if aug{let pc=pca::fit(&p.z,3)?;for(i,l)in pc.loadings.iter().enumerate(){for(c,v)in p.columns.iter().zip(l){writeln!(evidence,"{t},{h},{f},{recipe},loading,{i},{},{v:.17e}",c.name).unwrap();}writeln!(evidence,"{t},{h},{f},{recipe},eigenvalue,{i},value,{:.17e}",pc.eigenvalues[i]).unwrap();}for(r,v)in xt.iter_mut().zip(&p.z){r.extend(pc.project(v,3));}for(r,v)in xv.iter_mut().zip(&z){r.extend(pc.project(v,3));}}
    let months=tr.iter().map(|r|mi(&r.origin)).collect::<Vec<_>>();let m=bvar::Var::fit(&xt,&months,if aug{0.1}else{1.})?;for j in 0..m.means.len(){for(k,v)in [("mean",m.means[j]),("scale",m.scales[j]),("intercept",m.intercept[j])]{writeln!(evidence,"{t},{h},{f},{recipe},var,{j},{k},{v:.17e}").unwrap();}for(i,v)in m.transition[j].iter().enumerate(){writeln!(evidence,"{t},{h},{f},{recipe},transition,{j},{i},{v:.17e}").unwrap();}}return xv.iter().map(|r|m.forecast(r,bvar::steps(h),target)).collect::<Result<Vec<_>,_>>();
   }
   assert_eq!(f,"f04");assert_eq!(recipe,"native_equal_ridge1");let kept_names=p.columns.iter().map(|c|c.name.clone()).collect::<Vec<_>>();let groups=lag_groups(&kept_names,&flags);let d=LagDesign::fit(&p.z,groups,[0.25;4])?;let zt=p.z.iter().map(|r|d.project(r)).collect::<Vec<_>>();let m=RidgeSystem::new(&zt,&y)?.fit(1.)?;writeln!(evidence,"{t},{h},{f},{recipe},ridge,0,intercept,{:.17e}",m.intercept).unwrap();for(i,(a,w))in d.aggregates.iter().zip(&m.weights).enumerate(){for(k,v)in [("mean",a.mean),("scale",a.scale),("weight",*w)]{writeln!(evidence,"{t},{h},{f},{recipe},aggregate,{i},{}_{k},{v:.17e}",a.group.series).unwrap();}}Ok(z.iter().map(|r|m.predict(&d.project(r))).collect())
  })();
  match result{Ok(v)=>{passed+=1;writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},factor,passed,,,",p.columns.len()).unwrap();assert_eq!(v.len(),av.len());for(r,v)in av.iter().zip(v){assert!(v.is_finite());writeln!(pred,"{t},{h},{},{f},{recipe},{v:.17e},fixed_cutoff",r.origin).unwrap();np+=1;}},Err(e)=>writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{},factor,failed,,,{}",p.columns.len(),e.replace(',',";")).unwrap()}

 });
 assert_eq!(groups,10);if audit{assert_eq!((attempts,np),(0,0));}else{assert_eq!(attempts,10);}
 for w in [&mut pred,&mut fit,&mut prep,&mut support,&mut coef,&mut evidence,&mut grid]{w.flush().unwrap();}
 println!("PASS batch=C groups={groups} attempts={attempts} passed={passed} predictions={np}; no assessment outcomes read");
}
