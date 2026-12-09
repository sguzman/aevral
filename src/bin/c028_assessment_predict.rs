//! C028 B05 frozen refit and prediction only. No assessment outcomes accepted.
#[path="../inflation/classical.rs"] mod classical;
#[path="../inflation/direct_ar.rs"] mod direct_ar;
#[path="../inflation/state_space.rs"] mod state_space;
#[path="../inflation/arima.rs"] mod arima;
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
    let a:Vec<_>=env::args_os().collect();assert_eq!(a.len(),7,"selection train features cutoff-panel eligibility out");
    let out=PathBuf::from(&a[6]);fs::create_dir_all(&out).unwrap();
    let train=read_features(Path::new(&a[2]),true);let assess=read_features(Path::new(&a[3]),false);assert_eq!(train.len(),2428);assert_eq!(assess.len(),598);
    let mut elig=BTreeMap::new();rows(Path::new(&a[5]),"target,horizon,cutoff_et_month,maximum_matured_training_rows",|r|{if r[2]=="2021-01"{assert!(elig.insert((r[0].to_owned(),r[1].parse::<usize>().unwrap()),r[3].parse::<usize>().unwrap()).is_none());}});assert_eq!(elig.len(),10);
    let mut panel:BTreeMap<String,BTreeMap<i32,f64>>=BTreeMap::new();
    rows(Path::new(&a[4]),"series,reference_month,vintage_month,conservative_available_et_date,index_level",|r|{
        assert!(["PCPI","PCPIX"].contains(&r[0]));assert_eq!(r[2],"2020-12");assert_eq!(r[3],CUTOFF);
        let t=mi(r[1]);assert!(t<mi("2020-12")&&t>=mi("1998-12"));let v:f64=r[4].parse().unwrap();assert!(v>0.0&&v.is_finite());assert!(panel.entry(r[0].into()).or_default().insert(t,v).is_none());
    });assert_eq!(panel.len(),2);
    let mut selections=vec![];let mut unique=BTreeSet::new();
    rows(Path::new(&a[1]),"target,horizon,family,recipe,overall_winner,family_winner,fixed_control,development_rank",|r|{
        series(r[0]);let h=r[1].parse::<usize>().unwrap();assert!(elig.contains_key(&(r[0].to_owned(),h)));
        assert!(unique.insert((r[0].to_owned(),h,r[2].to_owned(),r[3].to_owned())));selections.push((r[0].to_owned(),h,r[2].to_owned(),r[3].to_owned()));
    });assert_eq!(selections.len(),57);
    let mut fits=BufWriter::new(File::create(out.join("final-fits.csv")).unwrap());
    let mut preds=BufWriter::new(File::create(out.join("assessment-predictions.csv")).unwrap());
    writeln!(fits,"target,horizon,family,recipe,cutoff,n,latest_label_or_vintage,status,intercept_or_center,means,scales,weights_or_params,sse,evaluations").unwrap();
    writeln!(preds,"target,horizon,origin_et_month,family,recipe,prediction_pp,provenance").unwrap();
    let mut cached:BTreeMap<(String,String),Option<arima::Model>>=BTreeMap::new();let(mut attempted,mut passed,mut np,mut failed_groups)=(0,0,0,0);
    for(t,h,f,r)in selections{
        let tr=train.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();assert_eq!(tr.len(),elig[&(t.clone(),h)]);
        let av=assess.iter().filter(|x|x.target==t&&x.h==h).collect::<Vec<_>>();assert_eq!(av.len(),match h{1=>68,3=>66,6=>63,12=>57,24=>45,_=>unreachable!()});
        let mut ar=None;let mut provenance="fixed_recipe".to_owned();
        if f=="b02"{
            let(p,tag)=r.strip_prefix("ar").unwrap().split_once("_ridge").unwrap();let p:usize=p.parse().unwrap();let lambda=match tag{"0"=>0.0,"001"=>0.01,"01"=>0.1,"1"=>1.0,_=>panic!("penalty")};
            let xs=tr.iter().map(|x|x.x.clone()).collect::<Vec<_>>();let ys=tr.iter().map(|x|x.y.unwrap()).collect::<Vec<_>>();
            let latest=tr.iter().map(|x|x.available.as_str()).max().unwrap();attempted+=1;
            match direct_ar::fit(&xs,&ys,p,lambda){
                Ok(m)=>{passed+=1;writeln!(fits,"{t},{h},{f},{r},{CUTOFF},{},{latest},passed,{:.17},{},{},{},,",tr.len(),m.intercept,serial(&m.means),serial(&m.scales),serial(&m.weights)).unwrap();ar=Some(m);}
                Err(_)=>{writeln!(fits,"{t},{h},{f},{r},{CUTOFF},{},{latest},failed,,,,,,",tr.len()).unwrap();failed_groups+=1;continue;}
            }
            provenance=format!("direct_ar_{CUTOFF}_n{}",tr.len());
        }else if f=="b03b"{
            let key=(t.clone(),r.clone());
            if !cached.contains_key(&key){
                let order=arima::ORDERS.into_iter().find(|o|format!("arima{}{}{}",o.0,o.1,o.2)==r).unwrap();
                let levels=&panel[series(&t)];let hist=(mi("1999-01")..=mi("2020-11")).map(|m|Some(100.0*(levels.get(&m)?/levels.get(&(m-1))?-1.0))).collect::<Vec<_>>();
                attempted+=1;let m=arima::fit(order,&hist);
                if let Some(m)=&m{passed+=1;writeln!(fits,"{t},ALL,{f},{r},{CUTOFF},{},2020-12,passed,{:.17},,,{},{:.17},{}",m.n,m.center,serial(&m.params),m.sse,m.evals).unwrap();}
                else{writeln!(fits,"{t},ALL,{f},{r},{CUTOFF},0,2020-12,failed,,,,,,").unwrap();}
                cached.insert(key.clone(),m);
            }
            if cached[&key].is_none(){failed_groups+=1;continue;}
            provenance="arima_vintage_2020-12".into();
        }
        for row in av{
            assert!(row.y.is_none());
            let p=match f.as_str(){
                "b01"=>{let i=classical::RECIPES.iter().position(|x|*x==r).unwrap();classical::references(&row.x,h).unwrap()[i].value},
                "b02"=>ar.as_ref().unwrap().predict(&row.x),
                "b03a"=>{let m=state_space::recipes().into_iter().find(|(n,_)|n==&r).unwrap().1;state_space::predict(m,&row.x,h).unwrap()},
                "b03b"=>arima::predict(cached[&(t.clone(),r.clone())].as_ref().unwrap(),&row.x,h).unwrap(),
                _=>panic!("unknown family")};
            assert!(p.is_finite());writeln!(preds,"{t},{h},{},{f},{r},{p:.17},{provenance}",row.origin).unwrap();np+=1;
        }
    }
    assert_eq!(attempted,15);if failed_groups==0{assert_eq!(np,3397);}
    fits.flush().unwrap();preds.flush().unwrap();
    println!("B05 prediction-only attempts={attempted} passed={passed} failed={} failed_groups={failed_groups} predictions={np}; no assessment outcomes read",attempted-passed);
}
