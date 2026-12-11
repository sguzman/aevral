//! C028 B05 frozen refit and prediction only. No assessment outcomes accepted.
#[path="../inflation/classical.rs"] mod classical;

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
fn main(){
 let a=env::args_os().collect::<Vec<_>>();assert_eq!(a.len(),4,"assessment roster output");
 let av=read_features(Path::new(&a[1]),false);assert_eq!(av.len(),598);
 let mut w=BufWriter::new(File::create(&a[3]).unwrap());writeln!(w,"target,horizon,origin_et_month,family,recipe,prediction_pp,provenance").unwrap();
 let(mut n,mut groups)=(0,0);
 rows(Path::new(&a[2]),"target,horizon,family,recipe,lock_reason,execution_route",|r|{
 if r[5]!="deterministic_reference"{return;}assert_eq!(r[2],"b01");let h=r[1].parse::<usize>().unwrap();let i=classical::RECIPES.iter().position(|x|*x==r[3]).unwrap();groups+=1;
 for x in av.iter().filter(|x|x.target==r[0]&&x.h==h){let p=classical::references(&x.x,h).unwrap()[i].value;assert!(p.is_finite());writeln!(w,"{},{h},{},b01,{},{p:.17},fixed_recipe",r[0],x.origin,r[3]).unwrap();n+=1;}
 });assert_eq!(groups,18);w.flush().unwrap();println!("PASS deterministic groups={groups} predictions={n}; zero fits, no outcomes");
}
