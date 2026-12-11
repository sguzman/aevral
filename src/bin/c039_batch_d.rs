//! C039 batch D: locked sequence architectures, fixed cutoff and contiguous causal windows.
#[path="../inflation/classical.rs"] mod classical;
#[path="../inflation/regularized.rs"] mod regularized;
#[path="../inflation/recurrent.rs"] mod recurrent;
#[path="../inflation/temporal.rs"] mod temporal;
#[path="../inflation/forecast_blocks.rs"] mod forecast_blocks;
#[path="../inflation/pca.rs"] mod pca;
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
 let a=env::args_os().collect::<Vec<_>>();assert!(a.len()==8||a.len()==9,"train assessment panel flags roster output batch [--audit-only]");let audit=a.len()==9;if audit{assert_eq!(a[8],"--audit-only");}assert_eq!(a[7],"D");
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
 let mut fit=out(&output,"fits.csv","target,horizon,family,recipe,cutoff,n_train,n_features,solver,status,width,seed,parameters,epochs,target_mean,target_scale,initial_objective,final_objective,error");
 let mut prep=out(&output,"preprocessing.csv","target,horizon,family,recipe,feature,status,finite,mean,scale");
 let mut support=out(&output,"support.csv","target,horizon,family,recipe,role,origin,available");
 let mut grid=out(&output,"eligibility.csv","target,horizon,family,recipe,n_train,n_eval,candidate,kept,status");
 let mut missing=out(&output,"unavailable.csv","target,horizon,family,recipe,origin,reason");
 let mut tokens=out(&output,"tokens.csv","target,horizon,family,recipe,origin,lag2,factor1,factor2,factor3");
 let mut windows=out(&output,"windows.csv","target,horizon,family,recipe,role,origin,start,length");
 let mut weights=out(&output,"weights.csv","target,horizon,family,recipe,index,value");
 let mut history=out(&output,"history.csv","target,horizon,family,recipe,epoch,mse,objective,grad_norm");
 let mut loads=out(&output,"loadings.csv","target,horizon,family,recipe,component,feature,loading,eigenvalue");
 let mut scaling=out(&output,"lag-scaling.csv","target,horizon,family,recipe,mean,scale");
 let(mut attempts,mut passed,mut np,mut groups,mut excluded)=(0,0,0,0,0);
 rows(Path::new(&a[5]),"target,horizon,family,recipe,lock_reason,execution_route",|r|{
  let(t,h,f,recipe)=(r[0],r[1].parse::<usize>().unwrap(),r[2],r[3]);if !["n02","n03","n04"].contains(&f){return;}groups+=1;assert_eq!(r[5],"new_fixed_cutoff_fit");
  let mut tr=train.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();let mut av=assess.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();tr.sort_by(|a,b|a.origin.cmp(&b.origin));av.sort_by(|a,b|a.origin.cmp(&b.origin));
  let(aug,tag)=recipe.split_once('_').unwrap();assert!(["cpi","factor"].contains(&aug));let augmented=aug=="factor";let(kind,seed)=tag.split_once("_h4_s").unwrap();let seed:u64=seed.parse().unwrap();assert!([42,137].contains(&seed));
  assert_eq!(tr.len(),match h{1=>251,3=>249,6=>246,12=>240,24=>228,_=>panic!()});assert_eq!(av.len(),match h{1=>68,3=>66,6=>63,12=>57,24=>45,_=>panic!()});
  // Origin-time features are identical across forecast horizons; use the union of origin-time features across horizons as a causal sequence backbone.
  let mut base=BTreeMap::new();for row in train.iter().chain(assess.iter()).filter(|x|x.target==t){let key=mi(&row.origin);if let Some(old)=base.insert(key,row){let old:&Row=old;assert_eq!(row.x[0].is_some(),old.x[0].is_some());if let (Some(x),Some(y))=(row.x[0],old.x[0]){assert!((x-y).abs()<=1e-10);}}}
  for row in tr.iter().chain(av.iter()){let b=base[&mi(&row.origin)];assert_eq!(row.x[0].is_some(),b.x[0].is_some());if let (Some(x),Some(y))=(row.x[0],b.x[0]){assert!((x-y).abs()<=1e-10);}}
  let first=*base.keys().next().unwrap();let has_window=|r:&Row|{let end=mi(&r.origin);let start=first.max(end-11);(start..=end).all(|m|base.get(&m).is_some_and(|v|v.x[0].is_some()))};
  assert!(tr.iter().all(|r|has_window(r)));
  av.retain(|r|{if has_window(r){true}else{excluded+=1;writeln!(missing,"{t},{h},{f},{recipe},{},missing_original_contiguous_lag2_window",r.origin).unwrap();false}});
  assert!(!av.is_empty());let nt=tr.len();let indices=&blocks[if augmented{"quarterly"}else{"cpi"}];let x=tr.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let p=prepare(&x,&names,indices).expect("preprocessing");assert!(!p.columns.is_empty());
  let kept=p.columns.iter().map(|c|(c.name.as_str(),c)).collect::<BTreeMap<_,_>>();for(name,status,n)in &p.decisions{if let Some(c)=kept.get(name.as_str()){writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},{:.17},{:.17}",c.mean,c.scale).unwrap()}else{writeln!(prep,"{t},{h},{f},{recipe},{name},{status},{n},,").unwrap()}}
  let lag=tr.iter().map(|r|r.x[0].unwrap()).collect::<Vec<_>>();let mu=lag.iter().sum::<f64>()/nt as f64;let sd=(lag.iter().map(|v|(v-mu).powi(2)).sum::<f64>()/nt as f64).sqrt();assert!(sd.is_finite()&&sd>1e-12);
  writeln!(grid,"{t},{h},{f},{recipe},{nt},{},{},{},eligible",av.len(),indices.len(),p.columns.len()).unwrap();
  for(role,v)in [("train",&tr),("eval",&av)]{for r in v{writeln!(support,"{t},{h},{f},{recipe},{role},{},{}",r.origin,r.available).unwrap();let end=mi(&r.origin);let start=first.max(end-11);writeln!(windows,"{t},{h},{f},{recipe},{role},{},{},{}",r.origin,base[&start].origin,end-start+1).unwrap();}}
  if audit{return;}attempts+=1;
  let data=(||->Result<(Vec<Vec<Vec<f64>>>,Vec<Vec<Vec<f64>>>),String>{
   let pc=if augmented{Some(pca::fit(&p.z,3)?)}else{None};if let Some(pc)=&pc{for(i,l)in pc.loadings.iter().enumerate(){for(c,v)in p.columns.iter().zip(l){writeln!(loads,"{t},{h},{f},{recipe},{},{},{v:.17e},{:.17e}",i+1,c.name,pc.eigenvalues[i]).unwrap();}}}
   writeln!(scaling,"{t},{h},{f},{recipe},{mu:.17e},{sd:.17e}").unwrap();let mut input=BTreeMap::new();for(m,row)in &base{if *m>mi(&av.last().unwrap().origin){break;}let Some(lag)=row.x[0]else{continue;};let mut v=vec![(lag-mu)/sd];if let Some(pc)=&pc{v.extend(pc.project(&transform(&row.x,&p.columns),3));writeln!(tokens,"{t},{h},{f},{recipe},{},{:.17e},{:.17e},{:.17e},{:.17e}",row.origin,v[0],v[1],v[2],v[3]).unwrap();}else{writeln!(tokens,"{t},{h},{f},{recipe},{},{:.17e},,,",row.origin,v[0]).unwrap();}input.insert(*m,v);}
   let window=|r:&Row|{let end=mi(&r.origin);(first.max(end-11)..=end).map(|m|input[&m].clone()).collect::<Vec<_>>()};Ok((tr.iter().map(|r|window(r)).collect(),av.iter().map(|r|window(r)).collect()))
  })();
  let y=tr.iter().map(|r|r.y.unwrap()).collect::<Vec<_>>();let dim=if augmented{4}else{1};
  let result=(||->Result<(Vec<f64>,Vec<(f64,f64,f64)>,Vec<f64>,f64,f64),String>{
   let (xt,xv)=data.as_ref().map_err(|e|e.clone())?;
   match f{
    "n02"=>{let k=match kind{"gru"=>recurrent::Kind::Gru,"lstm"=>recurrent::Kind::Lstm,_=>panic!()};let(m,e)=recurrent::Model::fit(k,xt,&y,4,seed)?;Ok((m.w.clone(),e.iter().map(|v|(v.mse,v.objective,v.grad_norm)).collect(),xv.iter().map(|v|m.predict(v)).collect(),m.mean,m.scale))}
    "n03"=>{let k=match kind{"attention"=>temporal::Kind::Attention,"tcn"=>temporal::Kind::Tcn,_=>panic!()};let(m,e)=temporal::Model::fit(k,xt,&y,4,seed)?;Ok((m.w.clone(),e.iter().map(|v|(v.mse,v.objective,v.grad_norm)).collect(),xv.iter().map(|v|m.predict(v)).collect(),m.mean,m.scale))}
    "n04"=>{let k=match kind{"ssm"=>forecast_blocks::Kind::Ssm,"mixer"=>forecast_blocks::Kind::Mixer,"blocks"=>forecast_blocks::Kind::Blocks,_=>panic!()};let(m,e)=forecast_blocks::Model::fit(k,xt,&y,4,seed)?;Ok((m.w.clone(),e.iter().map(|v|(v.mse,v.objective,v.grad_norm)).collect(),xv.iter().map(|v|m.predict(v)).collect(),m.mean,m.scale))}
    _=>unreachable!()
   }
  })();
  match result{Ok((w,e,v,mu,sd))=>{passed+=1;assert_eq!(e.len(),65);writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{dim},adam,passed,4,{seed},{},64,{mu:.17e},{sd:.17e},{:.17e},{:.17e},",w.len(),e[0].1,e[64].1).unwrap();for(i,w)in w.iter().enumerate(){writeln!(weights,"{t},{h},{f},{recipe},{i},{w:.17e}").unwrap();}for(i,(m,o,g))in e.iter().enumerate(){writeln!(history,"{t},{h},{f},{recipe},{i},{m:.17e},{o:.17e},{g:.17e}").unwrap();}assert_eq!(v.len(),av.len());for(r,v)in av.iter().zip(v){assert!(v.is_finite());writeln!(pred,"{t},{h},{},{f},{recipe},{v:.17e},fixed_cutoff",r.origin).unwrap();np+=1;}},
   Err(e)=>writeln!(fit,"{t},{h},{f},{recipe},{CUTOFF},{nt},{dim},adam,failed,4,{seed},,,,,,,{}",e.replace(',',";")).unwrap()}
 });
 assert_eq!(groups,20);if audit{assert_eq!((attempts,np),(0,0));}else{assert_eq!(attempts,20);}
 for w in [&mut pred,&mut fit,&mut prep,&mut support,&mut grid,&mut missing,&mut tokens,&mut windows,&mut weights,&mut history,&mut loads,&mut scaling]{w.flush().unwrap();}
 println!("PASS batch=D groups={groups} attempts={attempts} passed={passed} predictions={np} excluded={excluded}; no assessment outcomes read");
}
