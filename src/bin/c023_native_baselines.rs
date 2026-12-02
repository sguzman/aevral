use std::{collections::BTreeMap,env,fs,io::Write,path::Path};
#[derive(Clone)]
struct Row { d:i32, date:String,y:f64,x:[f64;6] }
fn day(s:&str)->i32 {
 let p:Vec<i32>=s.split('-').map(|v|v.parse().unwrap()).collect();
 let (y,m,d)=(p[0],p[1],p[2]);
 let y=y-if m<=2{1}else{0}; let era=y.div_euclid(400);let yo=y-era*400;
 let mp=m+if m>2{-3}else{9};
 era*146097+yo*365+yo/4-yo/100+(153*mp+2)/5+d-1-719468
}
fn avg(x:&[f64])->f64{x.iter().sum::<f64>()/x.len() as f64}
fn solve(mut a:[[f64;7];6])->[f64;6]{
 for k in 0..6{
 let p=(k..6).max_by(|&i,&j|a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap();
 a.swap(k,p);let v=a[k][k];assert!(v.abs()>1e-12);
 for j in k..7{a[k][j]/=v;}
 for i in 0..6{if i!=k{let v=a[i][k];for j in k..7{a[i][j]-=v*a[k][j];}}}
 }
 std::array::from_fn(|i|a[i][6])
}
fn ridge(train:&[Row],lambda:f64)->impl Fn(&Row)->f64 {
 let n=train.len() as f64;
 let mu:[f64;6]=std::array::from_fn(|j|train.iter().map(|r|r.x[j]).sum::<f64>()/n);
 let sd:[f64;6]=std::array::from_fn(|j|(train.iter().map(|r|(r.x[j]-mu[j]).powi(2)).sum::<f64>()/n).sqrt().max(1e-9));
 let ym=train.iter().map(|r|r.y).sum::<f64>()/n;
 let ys=(train.iter().map(|r|(r.y-ym).powi(2)).sum::<f64>()/n).sqrt().max(1e-9);
 let mut a=[[0.;7];6];
 for r in train {let z:[f64;6]=std::array::from_fn(|j|(r.x[j]-mu[j])/sd[j]);for i in 0..6{for j in 0..6{a[i][j]+=z[i]*z[j];}a[i][6]+=z[i]*(r.y-ym)/ys;}}
 for i in 0..6{a[i][i]+=lambda;}let w=solve(a);
 move |r|ym+ys*(0..6).map(|j|w[j]*(r.x[j]-mu[j])/sd[j]).sum::<f64>()
}
fn main(){
 let args:Vec<String>=env::args().collect();assert_eq!(args.len(),3);
 let input=fs::read_to_string(&args[1]).unwrap();let out=Path::new(&args[2]);fs::create_dir_all(out).unwrap();
 let mut data=BTreeMap::new();let mut lines=input.lines();assert_eq!(lines.next().unwrap(),"operating_date,hours,peak_mw,label_provenance");
 for l in lines {let p:Vec<_>=l.split(',').collect();assert_eq!(p.len(),4);assert_eq!(p[3],"annual_native_load_revision_unknown");let y:f64=p[2].parse().unwrap();assert!(y.is_finite()&&y>0.);assert!(data.insert(day(p[0]),(p[0].to_string(),y)).is_none());}
 assert_eq!(data.len(),1396);assert_eq!(*data.keys().next().unwrap(),day("2023-01-01"));assert_eq!(*data.keys().last().unwrap(),day("2026-10-31"));
 let mut rows=vec![];let mut coverage=fs::File::create(out.join("coverage.csv")).unwrap();writeln!(coverage,"date,partition,eligible,reason").unwrap();
 for (&d,(date,y)) in &data {
 let part=if d<=day("2024-12-31"){"train"}else if d<=day("2025-06-30"){"calibration"}else if d<=day("2025-12-31"){"holdout"}else{"reserved_2026"};
 let lags:Option<Vec<f64>>=[2,3,7,14].iter().map(|l|data.get(&(d-l)).map(|v|v.1)).collect();
 if let Some(v)=lags{let angle=std::f64::consts::TAU*(d+3).rem_euclid(7) as f64/7.;rows.push(Row{d,date:date.clone(),y:*y,x:[v[0],v[1],v[2],v[3],angle.sin(),angle.cos()]});writeln!(coverage,"{date},{part},1,").unwrap();}else{writeln!(coverage,"{date},{part},0,missing_calendar_lag").unwrap();}
 }
 let train:Vec<_>=rows.iter().filter(|r|r.d<=day("2024-12-31")).cloned().collect();
 let cal:Vec<_>=rows.iter().filter(|r|r.d>day("2024-12-31")&&r.d<=day("2025-06-30")).cloned().collect();
 let test:Vec<_>=rows.iter().filter(|r|r.d>day("2025-06-30")&&r.d<=day("2025-12-31")).cloned().collect();
 assert!(train.len()>=650&&cal.len()>=160&&test.len()>=160);
 let mut sums=[0.;7];let mut counts=[0.;7];for r in &train{let k=(r.d+3).rem_euclid(7) as usize;sums[k]+=r.y-r.x[0];counts[k]+=1.;}
 let models:Vec<(&str,Box<dyn Fn(&Row)->f64>)>=vec![
 ("lag2",Box::new(|r|r.x[0])),("lag7",Box::new(|r|r.x[2])),("lag_mean",Box::new(|r|(r.x[0]+r.x[1]+r.x[2])/3.)),
 ("weekday_lag2",Box::new(move|r|{let k=(r.d+3).rem_euclid(7) as usize;r.x[0]+sums[k]/(counts[k]+5.)})),
 ("ridge1",Box::new(ridge(&train,1.))),("ridge10",Box::new(ridge(&train,10.)))];
 let mut metrics=fs::File::create(out.join("metrics.csv")).unwrap();writeln!(metrics,"model,train,calibration,holdout,mae_mw,rmse_mw,wape,mean_error_mw,crps_mw,coverage80").unwrap();
 let mut preds=fs::File::create(out.join("predictions.csv")).unwrap();writeln!(preds,"model,date,actual_mw,predicted_mw,lo80,hi80,crps").unwrap();
 for (name,f) in models {
 let mut residual:Vec<f64>=cal.iter().map(|r|r.y-f(r)).collect();residual.sort_by(f64::total_cmp);
 let n=residual.len();let pair=residual.iter().flat_map(|a|residual.iter().map(move|b|(a-b).abs())).sum::<f64>()/(2.*(n*n) as f64);
 let (mut ae,mut se,mut err,mut crps,mut hit)=(0.,0.,0.,0.,0.);
 for r in &test {let p=f(r);let e=p-r.y;let lo=p+residual[((n-1) as f64*0.1).floor() as usize];let hi=p+residual[((n-1) as f64*0.9).ceil() as usize];let c=avg(&residual.iter().map(|v|(p+v-r.y).abs()).collect::<Vec<_>>())-pair;assert!(p.is_finite()&&c.is_finite());ae+=e.abs();se+=e*e;err+=e;crps+=c;if r.y>=lo&&r.y<=hi{hit+=1.;}writeln!(preds,"{name},{},{:.4},{p:.4},{lo:.4},{hi:.4},{c:.4}",r.date,r.y).unwrap();}
 let k=test.len() as f64;let total=test.iter().map(|r|r.y).sum::<f64>();writeln!(metrics,"{name},{},{},{},{:.6},{:.6},{:.8},{:.6},{:.6},{:.6}",train.len(),cal.len(),test.len(),ae/k,(se/k).sqrt(),ae/total,err/k,crps/k,hit/k).unwrap();
 }
 println!("Physical-only frozen split: {} train, {} calibration, {} holdout; six models",train.len(),cal.len(),test.len());
}
