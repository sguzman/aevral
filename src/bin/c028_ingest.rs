//! C028 B00: exact joins of frozen cohort keys and archived CPI index vintages.
//! No fitting or scoring. Assessment outcomes are deliberately not exported.
use std::{collections::{BTreeMap,BTreeSet},env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::{Path,PathBuf}};

const COHORT:&str="target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first";
const TARGETS:&str="target,reference_month,status,vintage_month,conservative_available_et_date,published_first_annualized_pp,index_derived_mom_pp,index_derived_annualized_pp,published_recent_annualized_pp";
const PANEL:&str="series,reference_month,vintage_month,conservative_available_et_date,index_level";
const SLOTS:usize=36;
type Levels=BTreeMap<(String,i32,i32),f64>;

fn month(s:&str)->i32 {
    assert_eq!(s.len(),7,"invalid month {s}");
    assert_eq!(&s[4..5],"-");
    let y:i32=s[..4].parse().unwrap();
    let m:i32=s[5..].parse().unwrap();
    assert!((1900..=2100).contains(&y)&&(1..=12).contains(&m));
    y*12+m-1
}
fn date_month(s:&str)->i32 {
    assert_eq!(s.len(),10);assert_eq!(&s[7..],"-01");month(&s[..7])
}
fn finite(s:&str)->f64 {let x:f64=s.parse().unwrap();assert!(x.is_finite());x}
fn series(target:&str)->&str {
    match target {
        "PCPI_SA_FIRST_VINTAGE_MOM"=>"PCPI",
        "PCPIX_SA_FIRST_VINTAGE_MOM"=>"PCPIX",
        _=>panic!("unknown target {target}")
    }
}
fn rows(path:&Path,header:&str,n:usize,mut f:impl FnMut(&[&str])) {
    let mut lines=BufReader::new(File::open(path).unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(),header);
    for line in lines {
        let l=line.unwrap();
        assert!(!l.contains('"'),"unexpected quoted CSV in {}",path.display());
        let cells=l.split(',').collect::<Vec<_>>();
        assert_eq!(cells.len(),n,"unexpected field count in {}",path.display());
        f(&cells);
    }
}
fn history(levels:&Levels,name:&str,o:i32)->Vec<Option<f64>> {
    let v=o-1;
    (0..SLOTS).map(|i|{
        let t=o-2-i as i32;
        let x=levels.get(&(name.to_owned(),v,t))?;
        let y=levels.get(&(name.to_owned(),v,t-1))?;
        let g=100.0*(x/y-1.0);
        assert!(g.is_finite());
        Some(g)
    }).collect()
}
fn mask(h:&[Option<f64>])->String {
    h.iter().take(12).map(|x|if x.is_some(){'1'}else{'0'}).collect()
}
fn partition(o:i32)->(&'static str,&'static str){
    if o<month("2012-01"){("train","")}
    else if o<month("2015-01"){("development","D1")}
    else if o<month("2017-01"){("development","D2")}
    else if o<month("2019-01"){("development","D3")}
    else if o<month("2021-01"){("gap","")}
    else {("assessment","")}
}
#[derive(Debug)]
struct Key { target:String, origin:String, o:i32, h:usize, t:i32, available:i32, part:String, line:String, lag_mask:String }
fn main(){
    let args:Vec<_>=env::args_os().collect();
    assert_eq!(args.len(),4,"usage: c028_ingest RECONCILED_DIR COHORT_CSV OUT_DIR");
    let src=PathBuf::from(&args[1]);let cohort=PathBuf::from(&args[2]);let out=PathBuf::from(&args[3]);
    let mut keys=Vec::new();let mut unique=BTreeSet::new();let mut needed=BTreeSet::new();
    rows(&cohort,COHORT,10,|r|{
        let name=series(r[0]);let o=month(r[2]);let h:usize=r[3].parse().unwrap();let t=month(r[4]);let a=date_month(r[5]);
        assert!([1,3,6,12,24].contains(&h));assert_eq!(t,o+h as i32-1);
        assert_eq!(a,t+2);assert!(a>o);assert_eq!(month(r[6]),o-1);
        assert_eq!((r[7],r[8]),partition(o));assert!(o>=month("2000-01")&&o<=month("2026-10"));
        if r[7]=="development"{assert!(a<=month("2021-01"));}
        assert!(r[1].starts_with(&format!("{}-01T",r[2])));
        assert_eq!(r[9].len(),12);assert!(r[9].chars().all(|x|x=='0'||x=='1'));assert!(r[9].contains('1'));
        assert!(unique.insert((r[0].to_owned(),o,h)));
        if r[7]!="assessment"{needed.insert((r[0].to_owned(),t));}
        keys.push(Key{target:r[0].into(),origin:r[1].into(),o,h,t,available:a,part:r[7].into(),line:r.join(","),lag_mask:r[9].into()});
        assert!(!name.is_empty());
    });
    assert!(!keys.is_empty());
    let mut levels=Levels::new();
    rows(&src.join("vintage-panel.csv"),PANEL,5,|r|{
        assert!(r[0]=="PCPI"||r[0]=="PCPIX");
        let t=month(r[1]);let v=month(r[2]);assert!(t<v);assert_eq!(date_month(r[3]),v+1);
        let x=finite(r[4]);assert!(x>0.0);assert!(levels.insert((r[0].into(),v,t),x).is_none());
    });
    assert_eq!(levels.len(),491790);
    let mut labels=BTreeMap::new();let mut label_keys=BTreeSet::new();
    rows(&src.join("candidate-targets.csv"),TARGETS,9,|r|{
        series(r[0]);let t=month(r[1]);let k=(r[0].to_owned(),t);
        assert!(label_keys.insert(k.clone()));
        if r[2]=="matched" {
            assert_eq!(month(r[3]),t+1);let a=date_month(r[4]);assert_eq!(a,t+2);
            // Parse outcomes only for preassessment-origin targets matured by cutoff.
            // A gap-origin long-horizon target may be observed after the cutoff.
            let value=if needed.contains(&k)&&a<=month("2021-01"){Some(finite(r[6]))}else{None};
            assert!(labels.insert(k,(a,value)).is_none());
        }else{assert_eq!(r[2],"missing_published_first");assert!(r[6].is_empty());}
    });
    assert_eq!(label_keys.len(),674);assert_eq!(labels.len(),670);
    fs::create_dir_all(&out).unwrap();
    let mut pre=BufWriter::new(File::create(out.join("preassessment.csv")).unwrap());
    let mut assess=BufWriter::new(File::create(out.join("assessment-features.csv")).unwrap());
    let hs=(0..SLOTS).map(|i|format!("lag{}",i+2)).collect::<Vec<_>>().join(",");
    writeln!(pre,"{COHORT},{hs},actual_pp").unwrap();
    writeln!(assess,"{COHORT},{hs}").unwrap();
    let mut counts=BTreeMap::<String,usize>::new();let mut withheld=0usize;
    for k in keys {
        let (a,label)=labels[&(k.target.clone(),k.t)];assert_eq!(a,k.available);
        let h=history(&levels,series(&k.target),k.o);
        assert_eq!(mask(&h),k.lag_mask);
        let values=h.iter().map(|x|x.map(|v|format!("{v:.17}")).unwrap_or_default()).collect::<Vec<_>>().join(",");
        if k.part=="assessment" {
            writeln!(assess,"{},{}",k.line,values).unwrap();
        }else if k.available<=month("2021-01"){
            let y=label.expect("matured preassessment label missing");
            writeln!(pre,"{},{},{y:.17}",k.line,values).unwrap();
        }else{
            // Later-maturing gap targets must not enter any frozen fit.
            assert_eq!(k.part,"gap");withheld+=1;continue;
        }
        *counts.entry(k.part).or_default()+=1;
        assert!(!k.origin.is_empty()&&k.h>0);
    }
    pre.flush().unwrap();assess.flush().unwrap();
    println!("PASS C028 B00 input joins: {:?}; withheld immature gap rows={withheld}; assessment outcomes not exported; zero fits",counts);
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn same_vintage_and_calendar_gap(){
        let o=month("2020-06");let mut p=Levels::new();
        p.insert(("PCPI".into(),o-1,o-2),102.0);
        p.insert(("PCPI".into(),o-1,o-3),100.0);
        p.insert(("PCPI".into(),o-1,o-5),98.0);
        p.insert(("PCPI".into(),o,o-4),999.0);
        let h=history(&p,"PCPI",o);
        assert!((h[0].unwrap()-2.0).abs()<1e-12);
        assert_eq!(h[1],None);assert_eq!(h[2],None);
        assert_eq!(mask(&h),"100000000000");
    }
    #[test] fn chronological_boundaries(){
        assert_eq!(partition(month("2011-12")),("train",""));
        assert_eq!(partition(month("2012-01")),("development","D1"));
        assert_eq!(partition(month("2015-01")),("development","D2"));
        assert_eq!(partition(month("2017-01")),("development","D3"));
        assert_eq!(partition(month("2019-01")),("gap",""));
        assert_eq!(partition(month("2021-01")),("assessment",""));
    }
    #[test] fn label_maturity(){
        let cutoff=month("2021-01");
        assert_eq!(month("2018-12")+24-1+2,cutoff);
        assert!(month("2019-01")+24-1+2>cutoff);
    }
}
