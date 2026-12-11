#[path="../inflation/regularized.rs"]
mod regularized;
use regularized::{prepare,transform,RidgeSystem};
use std::{collections::{BTreeMap,BTreeSet},fs::{self,File},io::{BufWriter,Write},path::Path};
type Key=(String,String,String);
fn table(p:&str)->Vec<Vec<String>>{let s=fs::read_to_string(p).unwrap();s.lines().map(|l|l.split(',').map(str::to_owned).collect()).collect()}
fn key(r:&[String])->Key{(r[0].clone(),r[1].clone(),r[2].clone())}
fn num(s:&str)->f64{let x:f64=s.parse().unwrap();assert!(x.is_finite());x}
fn haar(x:&[f64])->Vec<f64>{assert_eq!(x.len(),16);let a=[1,2,4,8,16].map(|n|x[..n].iter().sum::<f64>()/n as f64);vec![a[4],a[3]-a[4],a[2]-a[3],a[1]-a[2],a[0]-a[1]]}
fn output(p:&Path,name:&str,header:&str)->BufWriter<File>{let mut w=BufWriter::new(File::create(p.join(name)).unwrap());writeln!(w,"{header}").unwrap();w}
fn main(){
 let a:Vec<String>=std::env::args().collect();assert_eq!(a.len(),5);
 let h=table(&a[1]);let l=table(&a[2]);let support=table(&a[3]);let out=Path::new(&a[4]);fs::create_dir_all(out).unwrap();
 assert_eq!(h.len(),3119);assert_eq!(l.len(),2419);
 assert_eq!(&h[0][10..26],(2..18).map(|j|format!("lag{j}")).collect::<Vec<_>>().as_slice());
 let labels:BTreeMap<_,_>=l[1..].iter().map(|r|(key(r),r[3..9].iter().map(|v|num(v)).collect::<Vec<_>>())).collect();assert_eq!(labels.len(),2418);
 let tasks:BTreeSet<_>=h[1..].iter().map(|r|(r[0].clone(),r[1].clone())).collect();assert_eq!(tasks.len(),10);
 let mut expected=BTreeMap::new();for r in &support[1..]{assert!(expected.insert((r[0].clone(),r[1].clone(),r[2].clone(),r[4].clone(),r[5].clone()),r[6].parse::<usize>().unwrap()).is_none());}
 let mut trainout=output(out,"training.csv","target,horizon,fold,cutoff,origin_et_month,actual_pp,a16,d8,d4,d2,d1");
 let mut prepout=output(out,"preprocessing.csv","target,horizon,fold,feature_set,feature,decision,n,mean,scale");
 let mut fits=output(out,"fits.csv","target,horizon,fold,feature_set,component,lambda,n,intercept,kkt");
 let mut weights=output(out,"weights.csv","target,horizon,fold,feature_set,component,lambda,feature,weight");
 let mut preds=output(out,"predictions.csv","target,horizon,fold,origin_et_month,recipe,prediction_pp");
 let mut components=output(out,"component-predictions.csv","target,horizon,fold,origin_et_month,lambda,component,prediction_pp");
 let mut missing=output(out,"missing.csv","target,horizon,fold,origin_et_month,recipe,reason");
 let names:Vec<String>=h[0][10..31].to_vec();
 let recipes=["raw16_l1","raw16_l10","raw5_l1","raw5_l10","haar5_l1","haar5_l10","component_l1","component_l10","component_mixed"];
 let cn=["actual","a16","d8","d4","d2","d1"];
 let sets=[("raw16",(0..16).collect::<Vec<_>>()),("raw5",vec![0,1,3,7,15]),("haar5",(16..21).collect())];
 let (mut nf,mut np,mut nm,mut nc,mut nt)=(0,0,0,0,0);
 for (t,hor) in tasks{
  for (fold,cut) in [("D1","2012-01-01"),("D2","2015-01-01"),("D3","2017-01-01"),("assessment","2021-01-01")]{
   let rows:Vec<_>=h[1..].iter().filter(|r|r[0]==t&&r[1]==hor).collect();
   let tr:Vec<_>=rows.iter().copied().filter(|r|r[3]!="assessment"&&format!("{}-01",r[2]).as_str()<cut&&r[6].as_str()<cut&&r[8]=="1"&&r[9]=="1").collect();
   let te:Vec<_>=rows.iter().copied().filter(|r|if fold=="assessment"{r[3]=="assessment"}else{r[3]=="development"&&r[4]==fold}).collect();
   let good:Vec<_>=te.iter().copied().filter(|r|r[8]=="1").collect();
   let get=|role:&str,ok:&str|*expected.get(&(t.clone(),hor.clone(),fold.into(),role.into(),ok.into())).unwrap_or(&0);
   assert_eq!(tr.len(),get("train","1"));assert_eq!(good.len(),get("predict","1"));assert_eq!(te.len()-good.len(),get("predict","0"));assert_eq!(get("train","0"),0);
   let features=|r:&Vec<String>|{let x:Vec<_>=r[10..26].iter().map(|v|num(v)).collect();let c=haar(&x);for (a,b) in c.iter().zip(&r[26..31]){assert!((a-num(b)).abs()<1e-12);}x.into_iter().chain(c).map(Some).collect::<Vec<_>>()};
   let x:Vec<_>=tr.iter().map(|r|features(r)).collect();let xt:Vec<_>=good.iter().map(|r|features(r)).collect();
   let y:Vec<_>=tr.iter().map(|r|{let v=&labels[&key(r)];assert!((v[1..].iter().sum::<f64>()-v[0]).abs()<1e-12);writeln!(trainout,"{t},{hor},{fold},{cut},{},{}",r[2],v.iter().map(|x|format!("{x:.17e}")).collect::<Vec<_>>().join(",")).unwrap();nt+=1;v}).collect();
   let mut result=vec![vec![0.;9];good.len()];let mut cp=vec![[[0.;5];2];good.len()];
   for (si,(set,indices)) in sets.iter().enumerate(){
    let prep=prepare(&x,&names,indices).unwrap();
    for (name,decision,n) in &prep.decisions{let c=prep.columns.iter().find(|c|c.name==*name);let (m,s)=c.map(|c|(format!("{:.17e}",c.mean),format!("{:.17e}",c.scale))).unwrap_or_default();writeln!(prepout,"{t},{hor},{fold},{set},{name},{decision},{n},{m},{s}").unwrap();}
    let zt:Vec<_>=xt.iter().map(|r|transform(r,&prep.columns)).collect();
    for ci in 0..if si==2{6}else{1}{
     let yy:Vec<_>=y.iter().map(|v|v[ci]).collect();let sys=RidgeSystem::new(&prep.z,&yy).unwrap();
     for (li,lambda) in [1.,10.].into_iter().enumerate(){
      assert!(nf<640);nf+=1;let model=sys.fit(lambda).unwrap();
      writeln!(fits,"{t},{hor},{fold},{set},{},{lambda},{},{:.17e},{:.17e}",cn[ci],tr.len(),model.intercept,model.residual).unwrap();
      for (c,w) in prep.columns.iter().zip(&model.weights){writeln!(weights,"{t},{hor},{fold},{set},{},{lambda},{},{w:.17e}",cn[ci],c.name).unwrap();}
      for (i,z) in zt.iter().enumerate(){let p=model.predict(z);assert!(p.is_finite());if ci==0{result[i][si*2+li]=p;}else{cp[i][li][ci-1]=p;writeln!(components,"{t},{hor},{fold},{},{lambda},{},{p:.17e}",good[i][2],cn[ci]).unwrap();nc+=1;}}
     }
    }
   }
   for (i,r) in good.iter().enumerate(){let q=&mut result[i];q[6]=cp[i][0].iter().sum();q[7]=cp[i][1].iter().sum();q[8]=cp[i][1][..2].iter().sum::<f64>()+cp[i][0][2..].iter().sum::<f64>();assert!((q[6]-q[4]).abs()<1e-10&&(q[7]-q[5]).abs()<1e-10);for (recipe,v) in recipes.iter().zip(q){writeln!(preds,"{t},{hor},{fold},{},{recipe},{v:.17e}",r[2]).unwrap();np+=1;}}
   for r in te.iter().filter(|r|r[8]!="1"){for recipe in recipes{writeln!(missing,"{t},{hor},{fold},{},{recipe},incomplete_history",r[2]).unwrap();nm+=1;}}
  }
 }
 assert_eq!((nf,np,nm,nc,nt),(640,12474,468,13860,7392));
 for w in [&mut trainout,&mut prepout,&mut fits,&mut weights,&mut preds,&mut components,&mut missing]{w.flush().unwrap();}
 println!("PASS {nf} {np} {nm} {nc} {nt}");
}
