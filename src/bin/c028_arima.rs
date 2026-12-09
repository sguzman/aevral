//! B03b: fixed-fold recursive ARIMA tournament, development only.
#[path="../inflation/arima.rs"] mod arima;
use std::{collections::BTreeMap,env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::PathBuf};
fn mi(s:&str)->i32 {let y:i32=s[..4].parse().unwrap();let m:i32=s[5..7].parse().unwrap();assert!((1..=12).contains(&m));12*y+m-1}
fn fmt(m:i32)->String{format!("{:04}-{:02}",m/12,m%12+1)}
#[derive(Clone)]struct Row{target:String,h:usize,origin:String,fold:String,x:Vec<Option<f64>>,y:f64}
fn main(){
    let a:Vec<_>=env::args_os().collect();assert_eq!(a.len(),4);
    let out=PathBuf::from(&a[3]);fs::create_dir_all(&out).unwrap();
    let cutoffs=[("D1","2012-01"),("D2","2015-01"),("D3","2017-01")];
    let mut panel:BTreeMap<(String,i32),BTreeMap<i32,f64>>=BTreeMap::new();
    let mut lines=BufReader::new(File::open(&a[1]).unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(),"series,reference_month,vintage_month,conservative_available_et_date,index_level");
    for line in lines{let l=line.unwrap();let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),5);let v=mi(r[2]);let t=mi(r[1]);assert!(t<v);assert_eq!(r[3],format!("{}-01",fmt(v+1)));
        if cutoffs.iter().any(|(_,c)|mi(c)-1==v)&&t>=mi("1998-12"){let val:f64=r[4].parse().unwrap();assert!(val>0.0&&val.is_finite());assert!(panel.entry((r[0].into(),v)).or_default().insert(t,val).is_none());}
    }
    assert_eq!(panel.len(),6);
    let mut dev=vec![];let mut lines=BufReader::new(File::open(&a[2]).unwrap()).lines();
    let expected=format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|i|format!("lag{i}")).collect::<Vec<_>>().join(","));
    assert_eq!(lines.next().unwrap().unwrap(),expected);
    for line in lines{let l=line.unwrap();let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),47);assert!(["train","development","gap"].contains(&r[7]));if r[7]!="development"{continue;}
        assert!(r[5]<="2021-01-01");assert!(r[2]>="2012-01"&&r[2]<"2019-01");
        let x=r[10..46].iter().map(|s|if s.is_empty(){None}else{Some(s.parse::<f64>().unwrap())}).collect::<Vec<_>>();assert_eq!(x.iter().take(12).map(|v|if v.is_some(){'1'}else{'0'}).collect::<String>(),r[9]);
        dev.push(Row{target:r[0].into(),h:r[3].parse().unwrap(),origin:r[2].into(),fold:r[8].into(),x,y:r[46].parse().unwrap()});
    }
    assert_eq!(dev.len(),840);
    let mut fits=BufWriter::new(File::create(out.join("fits.csv")).unwrap());
    let mut preds=BufWriter::new(File::create(out.join("development-predictions.csv")).unwrap());
    let mut metrics=BufWriter::new(File::create(out.join("development-metrics.csv")).unwrap());
    writeln!(fits,"target,fold,recipe,cutoff,vintage,calendar_slots,observed_slots,objective_n,status,center,params,sse,evaluations,boundary_hits").unwrap();
    writeln!(preds,"target,horizon,fold,recipe,origin,prediction_pp,actual_pp").unwrap();
    writeln!(metrics,"target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp").unwrap();
    let(mut attempts,mut passed,mut np)=(0usize,0usize,0usize);
    for name in ["PCPI","PCPIX"]{let target=format!("{name}_SA_FIRST_VINTAGE_MOM");
        for order in arima::ORDERS{let arima::Order(p,d,q)=order;let recipe=format!("arima{p}{d}{q}");let mut pools:BTreeMap<usize,(usize,f64,f64,f64)>=BTreeMap::new();let mut complete=true;
            for (fold,cutoff) in cutoffs{let o=mi(cutoff);let levels=&panel[&(name.into(),o-1)];
                let history=(mi("1999-01")..=o-2).map(|t|Some(100.0*(levels.get(&t)?/levels.get(&(t-1))?-1.0))).collect::<Vec<_>>();
                let observed=history.iter().flatten().count();attempts+=1;
                let Some(m)=arima::fit(order,&history)else{complete=false;writeln!(fits,"{target},{fold},{recipe},{cutoff},{},{},{observed},0,failed,,,,,",fmt(o-1),history.len()).unwrap();continue;};
                passed+=1;let params=m.params.iter().map(|x|format!("{x:.17}")).collect::<Vec<_>>().join(";");let hits=m.params.iter().filter(|x|x.abs()>=0.95-1e-12).count();
                writeln!(fits,"{target},{fold},{recipe},{cutoff},{},{},{observed},{},passed,{:.17},{params},{:.17},{},{hits}",fmt(o-1),history.len(),m.n,m.center,m.sse,m.evals).unwrap();
                for h in [1,3,6,12,24]{let(mut n,mut ab,mut sq,mut bias)=(0usize,0.0,0.0,0.0);
                    for r in dev.iter().filter(|r|r.target==target&&r.h==h&&r.fold==fold){
                        let pred=arima::predict(&m,&r.x,h).expect("finite forecast");let e=pred-r.y;n+=1;np+=1;ab+=e.abs();sq+=e*e;bias+=e;
                        writeln!(preds,"{target},{h},{fold},{recipe},{},{pred:.17},{:.17}",r.origin,r.y).unwrap();
                    }
                    assert_eq!(n,if fold=="D1"{36}else{24});
                    writeln!(metrics,"{target},{h},{fold},{recipe},{n},{:.12},{:.12},{:.12}",ab/n as f64,(sq/n as f64).sqrt(),bias/n as f64).unwrap();
                    let pool=pools.entry(h).or_default();pool.0+=n;pool.1+=ab;pool.2+=sq;pool.3+=bias;
                }
            }
            if complete{for(h,(n,ab,sq,bias))in pools{assert_eq!(n,84);writeln!(metrics,"{target},{h},ALL,{recipe},{n},{:.12},{:.12},{:.12}",ab/n as f64,(sq/n as f64).sqrt(),bias/n as f64).unwrap();}}
        }
    }
    assert_eq!(attempts,48);fits.flush().unwrap();preds.flush().unwrap();metrics.flush().unwrap();println!("B03b development only attempts={attempts} passed={passed} failed={} predictions={np}",attempts-passed);
}
