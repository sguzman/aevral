//! Reproduce the C020 final aggregate directly from the durable verified archive.
use std::{fs,path::Path};
const STATIONS:[&str;10]=["KSAN","PHNL","LPMA","WSSS","KPHX","SEQM","KORD","NZAA","KLAX","KSEA"];
const RECIPES:[&str;5]=["base80","wide-control","mr14","mr91","mr364"];
fn read(p:&Path)->String{fs::read_to_string(p).unwrap_or_else(|e|panic!("{}: {e}",p.display()))}
fn n(s:&str)->f64{let x=s.parse::<f64>().unwrap();assert!(x.is_finite());x}
fn row(p:&Path,id:&str,h:usize)->(usize,f64,f64){
 let s=read(p);let mut rows=s.lines().skip(1).filter_map(|l|{let c=l.split(',').collect::<Vec<_>>();(c[0]==id&&c[1].parse::<usize>().unwrap()==h).then_some((c[2].parse::<usize>().unwrap(),n(c[3]),n(c[4])))});
 let r=rows.next().unwrap();assert!(rows.next().is_none());r
}
fn median(mut a:Vec<f64>)->f64{a.sort_by(f64::total_cmp);let k=a.len()/2;if a.len()%2==0{(a[k-1]+a[k])/2.}else{a[k]}}
fn main(){
 let root=Path::new("results/C020/verified");
 let mut table=String::from("icao,year,recipe,n,mae,rmse,mae24,daily_mae,skill_daily,delta_base80,delta_wide,relative_base80_pct,relative_wide_pct,fit_seconds,parameters\n");
 let mut changes:[[Vec<f64>;5];2]=std::array::from_fn(|_|std::array::from_fn(|_|Vec::new()));
 let mut wide_changes=changes.clone();
 let mut paired=String::from("icao,year,recipe,period,period_number,n,delta_base80,delta_wide\n");
 let mut availability=String::from("icao,year,tier,train_valid_fraction,eval_valid_fraction\n");
 let mut prior=String::from("icao,year,prior_model,prior_mae,cohort_status,best_mr_mae,delta_prior_mae\n");
 for id in STATIONS{
  for (fold,year) in [2024,2025].into_iter().enumerate(){
   let dir=root.join(id).join(year.to_string());
   assert_eq!(read(&dir.join("verification.csv")).trim(),format!("{id},{year},success"));
   assert_eq!(read(&dir.join("audit.log")).lines().filter(|l|l.ends_with(",pass")).count(),5);
   let base=row(&dir.join("base80/metrics.csv"),"base80",0);
   let wide=row(&dir.join("wide-control/metrics.csv"),"wide-control",0);
   let daily=row(&dir.join("base80/metrics.csv"),"daily",0);
   let status=read(&dir.join("status.csv"));let mut train=0;let mut eval=0;let mut best_mr=f64::INFINITY;
   for (j,recipe) in RECIPES.into_iter().enumerate(){
    let p=dir.join(recipe).join("metrics.csv");
    let (count,mae,rmse)=row(&p,recipe,0);assert_eq!(count,base.0);
    let lead=row(&p,recipe,24);assert_eq!(lead.0*24,count);
    assert_eq!(row(&p,"daily",0),daily);
    let s=status.lines().nth(j+1).unwrap().split(',').collect::<Vec<_>>();
    assert_eq!(s[2],recipe);assert_eq!(s[7],"success");train=s[3].parse::<usize>().unwrap();eval=s[4].parse::<usize>().unwrap();assert_eq!(eval*24,count);
    let b=100.*(mae/base.1-1.);let w=100.*(mae/wide.1-1.);
    changes[fold][j].push(b);wide_changes[fold][j].push(w);
    if j>=2{best_mr=best_mr.min(mae);}
    table+=&format!("{id},{year},{recipe},{count},{mae:.12},{rmse:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{b:.8},{w:.8},{},{}\n",lead.1,daily.1,1.-mae/daily.1,mae-base.1,mae-wide.1,s[6],s[5]);
    for (file,period,range) in [("metrics.csv","lead",0..25),("quarter-metrics.csv","quarter",1..5)]{
     for h in range{let r=row(&dir.join(recipe).join(file),recipe,h);let b=row(&dir.join("base80").join(file),"base80",h);let w=row(&dir.join("wide-control").join(file),"wide-control",h);assert_eq!(r.0,b.0);assert_eq!(r.0,w.0);paired+=&format!("{id},{year},{recipe},{period},{h},{},{:.12},{:.12}\n",r.0,r.1-b.1,r.1-w.1);}
    }
   }
   let scales=read(&dir.join("extra-scales.csv"));let mut totals=[[0usize;3];3];
   for l in scales.lines().skip(1){let p=l.split(',').collect::<Vec<_>>();if p[3]!="mean"{continue}let j=p[0].parse::<usize>().unwrap();let tier=if j<11{0}else if j<22{1}else{2};totals[tier][0]+=p[6].parse::<usize>().unwrap();totals[tier][1]+=p[7].parse::<usize>().unwrap();totals[tier][2]+=1;}
   for (j,[t,e,k]) in totals.into_iter().enumerate(){availability+=&format!("{id},{year},{},{:.12},{:.12}\n",["daily","weekly","21day"][j],t as f64/(k*train)as f64,e as f64/(k*eval)as f64);}
   if year==2025{
    let old=Path::new("results/C019/assessment/p13").join(id).join("metrics.csv");
    if old.exists(){let p=row(&old,"p13",0);assert_eq!(p.0,base.0);prior+=&format!("{id},{year},C019-P13,{:.12},count-and-original-base-parity,{best_mr:.12},{:.12}\n",p.1,best_mr-p.1);}
    else if id=="KLAX"{let p=row(Path::new("results/C018/verified/p13-metrics.csv"),"p13",0);prior+=&format!("{id},{year},C018-P13,{:.12},descriptive-prior-fit-start-2000,{best_mr:.12},{:.12}\n",p.1,best_mr-p.1);}
   }
  }
 }
 let out=Path::new("results/C020/final");fs::create_dir_all(out).unwrap();
 fs::write(out.join("metrics.csv"),table).unwrap();fs::write(out.join("paired-differences.csv"),paired).unwrap();fs::write(out.join("feature-availability.csv"),availability).unwrap();fs::write(out.join("prior-p13.csv"),prior).unwrap();
 let mut s=String::from("period,recipe,groups,mean_relative_base80_pct,median_relative_base80_pct,improved_base80,mean_relative_wide_pct,median_relative_wide_pct,improved_wide\n");
 for (j,recipe) in RECIPES.into_iter().enumerate(){
  for (label,b,w) in [("2024",changes[0][j].clone(),wide_changes[0][j].clone()),("2025",changes[1][j].clone(),wide_changes[1][j].clone()),("both",changes[0][j].iter().chain(&changes[1][j]).copied().collect(),wide_changes[0][j].iter().chain(&wide_changes[1][j]).copied().collect())]{
   let k=b.len();s+=&format!("{label},{recipe},{k},{:.8},{:.8},{},{:.8},{:.8},{}\n",b.iter().sum::<f64>()/k as f64,median(b.clone()),b.iter().filter(|&&x|x<0.).count(),w.iter().sum::<f64>()/k as f64,median(w.clone()),w.iter().filter(|&&x|x<0.).count());
  }
 }
 print!("{s}");fs::write(out.join("aggregate.csv"),s).unwrap();
}
