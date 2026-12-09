//! Development-only fixed-fold direct AR grid.
#[path="../inflation/direct_ar.rs"] mod direct_ar;
use std::{collections::BTreeMap,env,fs::{self,File},io::{BufRead,BufReader,BufWriter,Write},path::PathBuf};
#[derive(Clone)]
struct Row{origin:String,available:String,partition:String,fold:String,x:Vec<Option<f64>>,y:f64}
fn main(){
    let a:Vec<_>=env::args_os().collect();assert_eq!(a.len(),3);
    let out=PathBuf::from(&a[2]);fs::create_dir_all(&out).unwrap();
    let mut lines=BufReader::new(File::open(&a[1]).unwrap()).lines();
    let header=lines.next().unwrap().unwrap();
    let expected=format!("target,origin_utc,origin_et_month,horizon,reference_month,target_available_et_date,source_vintage,partition,development_fold,lag_mask_newest_first,{},actual_pp",(2..38).map(|i|format!("lag{i}")).collect::<Vec<_>>().join(","));
    assert_eq!(header,expected);
    let mut groups:BTreeMap<(String,usize),Vec<Row>>=BTreeMap::new();
    for line in lines{
        let l=line.unwrap();let r=l.split(',').collect::<Vec<_>>();assert_eq!(r.len(),47);
        assert!(["train","development","gap"].contains(&r[7]));
        assert!(r[5]<="2021-01-01");
        let x=r[10..46].iter().map(|s|if s.is_empty(){None}else{Some(s.parse::<f64>().unwrap())}).collect();
        groups.entry((r[0].into(),r[3].parse().unwrap())).or_default().push(Row{origin:r[2].into(),available:r[5].into(),partition:r[7].into(),fold:r[8].into(),x,y:r[46].parse().unwrap()});
    }
    assert_eq!(groups.len(),10);
    let mut preds=BufWriter::new(File::create(out.join("development-predictions.csv")).unwrap());
    let mut fits=BufWriter::new(File::create(out.join("fits.csv")).unwrap());
    let mut metrics=BufWriter::new(File::create(out.join("development-metrics.csv")).unwrap());
    writeln!(preds,"target,horizon,fold,recipe,origin,prediction_pp,actual_pp,missing_features").unwrap();
    writeln!(fits,"target,horizon,fold,recipe,cutoff,n,latest_label_date,status,intercept,means,scales,weights,error").unwrap();
    writeln!(metrics,"target,horizon,fold,recipe,n,mae_pp,rmse_pp,bias_pp,missing_features").unwrap();
    let mut attempts=0;let mut passed=0;let mut predictions=0;
    for ((target,h),rows) in groups{
        for p in [1,3,6,12]{
            for (lambda,tag) in [(0.0,"0"),(0.01,"001"),(0.1,"01"),(1.0,"1")]{
                let recipe=format!("ar{p}_ridge{tag}");
                let mut pool=(0usize,0.0,0.0,0.0,0usize);let mut folds=0;
                for (fold,cutoff,expected_n,dev_n) in [("D1","2012-01-01",144-h,36),("D2","2015-01-01",180-h,24),("D3","2017-01-01",204-h,24)]{
                    let train=rows.iter().filter(|r|r.origin.as_str()< &cutoff[..7]&&r.available.as_str()<=cutoff&&r.partition!="gap").collect::<Vec<_>>();
                    assert_eq!(train.len(),expected_n);
                    let dev=rows.iter().filter(|r|r.partition=="development"&&r.fold==fold).collect::<Vec<_>>();assert_eq!(dev.len(),dev_n);
                    let latest=train.iter().map(|r|r.available.as_str()).max().unwrap();
                    let x=train.iter().map(|r|r.x.clone()).collect::<Vec<_>>();let y=train.iter().map(|r|r.y).collect::<Vec<_>>();
                    attempts+=1;
                    match direct_ar::fit(&x,&y,p,lambda){
                        Err(e)=>writeln!(fits,"{target},{h},{fold},{recipe},{cutoff},{},{latest},failed,,,,,{}",train.len(),e.replace(',',";")).unwrap(),
                        Ok(m)=>{
                            let serial=|v:&[f64]|v.iter().map(|x|format!("{x:.17}")).collect::<Vec<_>>().join(";");
                            writeln!(fits,"{target},{h},{fold},{recipe},{cutoff},{},{latest},passed,{:.17},{},{},{},",train.len(),m.intercept,serial(&m.means),serial(&m.scales),serial(&m.weights)).unwrap();
                            passed+=1;folds+=1;
                            let(mut n,mut ab,mut sq,mut bias,mut missing)=(0usize,0.0,0.0,0.0,0usize);
                            for r in dev {
                                let pred=m.predict(&r.x);assert!(pred.is_finite());
                                let e=pred-r.y;let miss=r.x[..p].iter().filter(|v|v.is_none()).count();
                                n+=1;ab+=e.abs();sq+=e*e;bias+=e;missing+=miss;predictions+=1;
                                writeln!(preds,"{target},{h},{fold},{recipe},{},{pred:.17},{:.17},{miss}",r.origin,r.y).unwrap();
                            }
                            writeln!(metrics,"{target},{h},{fold},{recipe},{n},{:.12},{:.12},{:.12},{missing}",ab/n as f64,(sq/n as f64).sqrt(),bias/n as f64).unwrap();
                            pool.0+=n;pool.1+=ab;pool.2+=sq;pool.3+=bias;pool.4+=missing;
                        }
                    }
                }
                if folds==3{let(n,ab,sq,bias,missing)=pool;assert_eq!(n,84);writeln!(metrics,"{target},{h},ALL,{recipe},{n},{:.12},{:.12},{:.12},{missing}",ab/n as f64,(sq/n as f64).sqrt(),bias/n as f64).unwrap();}
            }
        }
    }
    assert_eq!(attempts,480);
    preds.flush().unwrap();fits.flush().unwrap();metrics.flush().unwrap();
    println!("B02 development only attempts={attempts} passed={passed} failed={} predictions={predictions}",attempts-passed);
}
