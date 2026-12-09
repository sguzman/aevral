//! C028 B03a development-only fixed parameter state-space forecasts.
#[path = "../inflation/state_space.rs"]
mod state_space;
use std::{collections::BTreeMap,env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::PathBuf};
#[derive(Default)]
struct Metrics { n:usize, abs:f64, sq:f64, bias:f64, fallback:usize }
impl Metrics {
    fn add(&mut self,e:f64,fb:bool) {
        assert!(e.is_finite());
        self.n+=1;self.abs+=e.abs();self.sq+=e*e;self.bias+=e;self.fallback+=usize::from(fb);
    }
}
fn main(){
    let a:Vec<_>=env::args_os().collect();assert_eq!(a.len(),3,"usage: c028_state_space PREASSESSMENT_CSV OUTPUT_DIR");
    let input=PathBuf::from(&a[1]);let out=PathBuf::from(&a[2]);fs::create_dir_all(&out).unwrap();
    let mut lines=BufReader::new(File::open(input).unwrap()).lines();
    let header=lines.next().unwrap().unwrap();
    let expected=format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|i|format!("lag{i}")).collect::<Vec<_>>().join(","));
    assert_eq!(header,expected);
    let mut pred=BufWriter::new(File::create(out.join("development-predictions.csv")).unwrap());
    writeln!(pred,"target,origin_et_month,horizon,fold,recipe,prediction_pp,actual_pp,fallback").unwrap();
    let mut scores:BTreeMap<(String,usize,String,String),Metrics>=BTreeMap::new();
    let mut n=0usize;let mut keys=std::collections::BTreeSet::new();
    for line in lines {
        let line=line.unwrap();let r:Vec<_>=line.split(',').collect();assert_eq!(r.len(),47);
        assert!(["train","development","gap"].contains(&r[7]));
        if r[7]!="development"{continue;}
        assert!(["D1","D2","D3"].contains(&r[8]));
        assert!(r[2]>="2012-01"&&r[2]<"2019-01");
        assert!(r[5]<="2021-01-01");
        let h:usize=r[3].parse().unwrap();
        assert!(keys.insert((r[0].to_owned(),r[2].to_owned(),h)));
        let history=r[10..46].iter().map(|x|if x.is_empty(){None}else{Some(x.parse::<f64>().unwrap())}).collect::<Vec<_>>();
        let y:f64=r[46].parse().unwrap();assert!(y.is_finite());
        assert_eq!(history.iter().take(12).map(|x|if x.is_some(){'1'}else{'0'}).collect::<String>(),r[9]);
        for (recipe,model) in state_space::recipes(){
            let value=state_space::predict(model,&history,h).expect("finite state space forecast");
            let fallback=false;
            writeln!(pred,"{},{},{},{},{},{:.17},{:.17},{}",r[0],r[2],h,r[8],recipe,value,y,u8::from(fallback)).unwrap();
            for fold in [r[8],"ALL"] {
                scores.entry((r[0].to_owned(),h,fold.to_owned(),recipe.to_string())).or_default().add(value-y,fallback);
            }
        }
        n+=1;
    }
    assert_eq!(n,840);assert_eq!(scores.len(),880);
    pred.flush().unwrap();
    let mut csv=BufWriter::new(File::create(out.join("development-metrics.csv")).unwrap());
    writeln!(csv,"target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,fallbacks").unwrap();
    for ((t,h,f,r),m) in scores {
        let n=m.n as f64;
        writeln!(csv,"{t},{h},{f},{r},{},{:.12},{:.12},{:.12},{}",m.n,m.abs/n,(m.sq/n).sqrt(),m.bias/n,m.fallback).unwrap();
    }
    csv.flush().unwrap();
    println!("PASS B03a development-only: {n} keys, {} predictions, 22 recipes, zero fitted parameters; no assessment outcomes",n*state_space::recipes().len());
}
