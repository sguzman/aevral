use std::{collections::BTreeMap,env,fs,io::Write,path::Path};
#[derive(Clone)]
struct Row { d:i32, date:String,y:f64,x:[f64;6], weather:Vec<f64> }
fn day(s:&str)->i32 {
 let p:Vec<i32>=s.split('-').map(|v|v.parse().unwrap()).collect();
 let (y,m,d)=(p[0],p[1],p[2]);
 let y=y-if m<=2{1}else{0}; let era=y.div_euclid(400);let yo=y-era*400;
 let mp=m+if m>2{-3}else{9};
 era*146097+yo*365+yo/4-yo/100+(153*mp+2)/5+d-1-719468
}
fn avg(x:&[f64])->f64{x.iter().sum::<f64>()/x.len() as f64}
fn features(r:&Row,mode:usize)->Vec<f64>{
 if mode==0{return r.x.to_vec();}
 let mut v=if mode==1{r.x[4..].to_vec()}else{r.x.to_vec()};
 let means:Vec<f64>=r.weather.chunks_exact(8).map(avg).collect();
 if mode==3{v.extend(&means);}else{v.extend(&r.weather);}
 for t in means{v.push((18.-t).max(0.));v.push((t-22.).max(0.));}
 v
}
fn solve(mut a:Vec<Vec<f64>>)->Vec<f64>{
 let n=a.len();
 for k in 0..n{
 let p=(k..n).max_by(|&i,&j|a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap();
 a.swap(k,p);let v=a[k][k];assert!(v.abs()>1e-12);
 for j in k..=n{a[k][j]/=v;}
 for i in 0..n{if i!=k{let v=a[i][k];for j in k..=n{let q=a[k][j];a[i][j]-=v*q;}}}
 }
 (0..n).map(|i|a[i][n]).collect()
}
fn ridge(train:&[Row],lambda:f64,mode:usize)->impl Fn(&Row)->f64 {
 let n=train.len() as f64;
 let xx:Vec<_>=train.iter().map(|r|features(r,mode)).collect();
 let p=xx[0].len();
 let mu:Vec<f64>=(0..p).map(|j|xx.iter().map(|x|x[j]).sum::<f64>()/n).collect();
 let sd:Vec<f64>=(0..p).map(|j|(xx.iter().map(|x|(x[j]-mu[j]).powi(2)).sum::<f64>()/n).sqrt().max(1e-9)).collect();
 let ym=train.iter().map(|r|r.y).sum::<f64>()/n;
 let ys=(train.iter().map(|r|(r.y-ym).powi(2)).sum::<f64>()/n).sqrt().max(1e-9);
 let mut a=vec![vec![0.;p+1];p];
 for (r,x) in train.iter().zip(xx){let z:Vec<f64>=(0..p).map(|j|(x[j]-mu[j])/sd[j]).collect();for i in 0..p{for j in 0..p{a[i][j]+=z[i]*z[j];}a[i][p]+=z[i]*(r.y-ym)/ys;}}
 for i in 0..p{a[i][i]+=lambda;}let w=solve(a);
 move |r|{let x=features(r,mode);ym+ys*(0..p).map(|j|w[j]*(x[j]-mu[j])/sd[j]).sum::<f64>()}
}
fn main(){
 let args:Vec<String>=env::args().collect();assert_eq!(args.len(),4);
 let input=fs::read_to_string(&args[1]).unwrap();let out=Path::new(&args[3]);fs::create_dir_all(out).unwrap();
 let mut data=BTreeMap::new();let mut lines=input.lines();assert_eq!(lines.next().unwrap(),"operating_date,hours,peak_mw,label_provenance");
 for l in lines {let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),4);assert_eq!(p[3],"annual_native_load_revision_unknown");let y:f64=p[2].parse().unwrap();assert!(y.is_finite()&&y>0.);assert!(data.insert(day(p[0]),(p[0].to_string(),y)).is_none());}
 assert_eq!(data.len(),1396);assert_eq!(*data.keys().next().unwrap(),day("2023-01-01"));assert_eq!(*data.keys().last().unwrap(),day("2026-10-31"));
 let weather_input=fs::read_to_string(&args[2]).unwrap();
 let mut wl=weather_input.lines();
 let header=wl.next().unwrap();
 let mut expected=vec!["operating_date".to_string(),"peak_mw".into(),"label_provenance".into()];
 for h in [6,15,21]{for l in ["abilene","austin","corpus_christi","dallas","houston","midland","san_antonio","tyler"]{expected.push(format!("temp_c_{h:02}_{l}"));}}
 assert_eq!(header,expected.join(","));
 let mut weather=BTreeMap::new();
 for l in wl{let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),27);let d=day(p[0]);assert!(d<=day("2025-12-31"));assert_eq!(p[2],"annual_native_load_revision_unknown");assert_eq!(p[1].parse::<f64>().unwrap(),data[&d].1);let v:Vec<f64>=p[3..].iter().map(|s|s.parse().unwrap()).collect();assert!(v.iter().all(|x|x.is_finite()));assert!(weather.insert(d,v).is_none());}
 assert_eq!(weather.len(),1093);
 let mut rows=vec![];let mut coverage=fs::File::create(out.join("coverage.csv")).unwrap();writeln!(coverage,"date,partition,eligible,reason").unwrap();
 for (&d,(date,y)) in &data {
 if d>day("2025-12-31"){continue;}
 let part=if d<=day("2024-12-31"){"train"}else if d<=day("2025-06-30"){"calibration"}else if d<=day("2025-12-31"){"holdout"}else{"reserved_2026"};
 if d==day("2023-05-23"){writeln!(coverage,"{date},{part},0,timestamp_exception").unwrap();continue;}
 let w=weather.get(&d).expect("missing weather on native date");
 let lags:Option<Vec<f64>>=[2,3,7,14].iter().map(|l|data.get(&(d-l)).map(|v|v.1)).collect();
 if let Some(v)=lags{let angle=std::f64::consts::TAU*(d+3).rem_euclid(7) as f64/7.;rows.push(Row{d,date:date.clone(),y:*y,x:[v[0],v[1],v[2],v[3],angle.sin(),angle.cos()],weather:w.clone()});writeln!(coverage,"{date},{part},1,").unwrap();}else{writeln!(coverage,"{date},{part},0,missing_calendar_lag").unwrap();}
 }
 let train:Vec<_>=rows.iter().filter(|r|r.d<=day("2024-12-31")).cloned().collect();
 let cal:Vec<_>=rows.iter().filter(|r|r.d>day("2024-12-31")&&r.d<=day("2025-06-30")).cloned().collect();
 let test:Vec<_>=rows.iter().filter(|r|r.d>day("2025-06-30")&&r.d<=day("2025-12-31")).cloned().collect();
 assert!(train.len()>=650&&cal.len()>=160&&test.len()>=160);
 let mut sums=[0.;7];let mut counts=[0.;7];for r in &train{let k=(r.d+3).rem_euclid(7) as usize;sums[k]+=r.y-r.x[0];counts[k]+=1.;}
 let models:Vec<(&str,Box<dyn Fn(&Row)->f64>)>=vec![
 ("lag2",Box::new(|r|r.x[0])),("lag7",Box::new(|r|r.x[2])),("lag_mean",Box::new(|r|(r.x[0]+r.x[1]+r.x[2])/3.)),
 ("weekday_lag2",Box::new(move|r|{let k=(r.d+3).rem_euclid(7) as usize;r.x[0]+sums[k]/(counts[k]+5.)})),
 ("ridge1",Box::new(ridge(&train,1.,0))),("ridge10",Box::new(ridge(&train,10.,0))),
 ("weather_calendar1",Box::new(ridge(&train,1.,1))),("weather_calendar10",Box::new(ridge(&train,10.,1))),
 ("weather_lags1",Box::new(ridge(&train,1.,2))),("weather_lags10",Box::new(ridge(&train,10.,2))),
 ("weather_aggregate1",Box::new(ridge(&train,1.,3))),("weather_aggregate10",Box::new(ridge(&train,10.,3)))];
 let mut threshold=fs::File::create(out.join("thresholds.csv")).unwrap();writeln!(threshold,"model,threshold_mw,n,events,non_events,brier,observed_frequency,mean_probability").unwrap();
 let mut reliability=fs::File::create(out.join("reliability.csv")).unwrap();writeln!(reliability,"model,bin,n,mean_probability,observed_frequency").unwrap();
 let mut metrics=fs::File::create(out.join("metrics.csv")).unwrap();writeln!(metrics,"model,train,calibration,holdout,mae_mw,rmse_mw,wape,mean_error_mw,crps_mw,coverage80").unwrap();
 let mut preds=fs::File::create(out.join("predictions.csv")).unwrap();writeln!(preds,"model,date,actual_mw,predicted_mw,lo80,hi80,crps").unwrap();
 for (name,f) in models {
 let mut residual:Vec<f64>=cal.iter().map(|r|r.y-f(r)).collect();residual.sort_by(f64::total_cmp);
 let n=residual.len();let pair=residual.iter().flat_map(|a|residual.iter().map(move|b|(a-b).abs())).sum::<f64>()/(2.*(n*n) as f64);
 let mut totals=[[0.;4];8]; let mut bins=[[0.;3];10];
 let (mut ae,mut se,mut err,mut crps,mut hit)=(0.,0.,0.,0.,0.);
 for r in &test {let p=f(r);for (i,t) in (50000..=85000).step_by(5000).enumerate(){let t=t as f64;let prob=residual.iter().filter(|&&v|p+v>t).count() as f64/n as f64;let event=if r.y>t{1.}else{0.};let b=((prob*10.) as usize).min(9);totals[i][0]+=1.;totals[i][1]+=event;totals[i][2]+=(prob-event).powi(2);totals[i][3]+=prob;bins[b][0]+=1.;bins[b][1]+=prob;bins[b][2]+=event;}let e=p-r.y;let lo=p+residual[((n-1) as f64*0.1).floor() as usize];let hi=p+residual[((n-1) as f64*0.9).ceil() as usize];let c=avg(&residual.iter().map(|v|(p+v-r.y).abs()).collect::<Vec<_>>())-pair;assert!(p.is_finite()&&c.is_finite());ae+=e.abs();se+=e*e;err+=e;crps+=c;if r.y>=lo&&r.y<=hi{hit+=1.;}writeln!(preds,"{name},{},{:.4},{p:.4},{lo:.4},{hi:.4},{c:.4}",r.date,r.y).unwrap();}
 for (i,v) in totals.iter().enumerate(){writeln!(threshold,"{name},{},{},{},{},{:.10},{:.10},{:.10}",50000+i*5000,v[0],v[1],v[0]-v[1],v[2]/v[0],v[1]/v[0],v[3]/v[0]).unwrap();}
 for (i,v) in bins.iter().enumerate(){if v[0]>0.{writeln!(reliability,"{name},{i},{},{:.10},{:.10}",v[0],v[1]/v[0],v[2]/v[0]).unwrap();}else{writeln!(reliability,"{name},{i},0,,").unwrap();}}
 let k=test.len() as f64;let total=test.iter().map(|r|r.y).sum::<f64>();writeln!(metrics,"{name},{},{},{},{:.6},{:.6},{:.8},{:.6},{:.6},{:.6}",train.len(),cal.len(),test.len(),ae/k,(se/k).sqrt(),ae/total,err/k,crps/k,hit/k).unwrap();
 }
 println!("Matched retrospective weather split: {} train, {} calibration, {} holdout; twelve models",train.len(),cal.len(),test.len());
}

#[cfg(test)] mod tests {use super::*;#[test] fn feature_shapes(){let r=Row{d:0,date:String::new(),y:1.,x:[0.;6],weather:vec![10.;24]};assert_eq!(features(&r,0).len(),6);assert_eq!(features(&r,1).len(),32);assert_eq!(features(&r,2).len(),36);assert_eq!(features(&r,3).len(),15);assert_eq!(&features(&r,3)[9..],&[8.,0.,8.,0.,8.,0.]);}#[test] fn linear_solver(){let w=solve(vec![vec![2.,0.,6.],vec![0.,4.,8.]]);assert_eq!(w,vec![3.,2.]);}}
