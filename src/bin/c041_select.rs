use std::{collections::BTreeMap,fs,io::{BufWriter,Write},path::Path};
type Id=(String,String);
type Task=(String,String);
type Series=BTreeMap<(String,String),f64>;
fn mean(v:&[f64])->f64{v.iter().sum::<f64>()/v.len() as f64}
fn mae(v:&[f64])->f64{v.iter().map(|x|x.abs()).sum::<f64>()/v.len() as f64}
fn mse(v:&[f64])->f64{v.iter().map(|x|x*x).sum::<f64>()/v.len() as f64}
fn select(v:&[(usize,usize,f64)],cross:bool,ids:&[Id])->(usize,usize){
 v.iter().filter(|(i,j,x)|x.is_finite()&&(!cross||ids[*i].0!=ids[*j].0))
 .min_by(|a,b|a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1))).map(|x|(x.0,x.1)).unwrap()
}
fn main(){
 let args:Vec<_>=std::env::args().collect();assert_eq!(args.len(),3);
 let data=fs::read_to_string(&args[1]).unwrap();let mut lines=data.lines();
 assert_eq!(lines.next().unwrap(),"target,horizon,family,recipe,fold,origin,available_date,error_pp");
 let mut tasks=BTreeMap::<Task,BTreeMap<Id,Series>>::new();
 for l in lines{let r:Vec<_>=l.split(',').collect();assert_eq!(r.len(),8);assert!(r[6]<"2021-01-01");
 let v:f64=r[7].parse().unwrap();assert!(v.is_finite());
 assert!(tasks.entry((r[0].into(),r[1].into())).or_default().entry((r[2].into(),r[3].into())).or_default().insert((r[4].into(),r[5].into()),v).is_none());}
 assert_eq!(tasks.len(),10);assert_eq!(tasks.values().map(|m|m.len()).sum::<usize>(),209);
 let out=Path::new(&args[2]);fs::create_dir_all(out).unwrap();
 let mut pairs=BufWriter::new(fs::File::create(out.join("pairs.csv")).unwrap());
 let mut mem=BufWriter::new(fs::File::create(out.join("membership.csv")).unwrap());
 writeln!(pairs,"target,horizon,family_a,recipe_a,family_b,recipe_b,n,correlation,covariance,pair_mae,mae_a,mae_b,mse_a,mse_b").unwrap();
 writeln!(mem,"target,horizon,ensemble,family,recipe,weight_num,weight_den").unwrap();
 let mut np=0;let mut nm=0;
 for ((t,h),m) in tasks{
 let ids:Vec<_>=m.keys().cloned().collect();let series:Vec<_>=m.values().collect();
 let keys:Vec<_>=series[0].keys().cloned().collect();let n=keys.len();assert!(n>=60);
 assert!(series.iter().all(|s|s.keys().eq(keys.iter())));
 let v:Vec<Vec<f64>>=series.iter().map(|s|s.values().copied().collect()).collect();
 let means:Vec<_>=v.iter().map(|x|mean(x)).collect();
 let maes:Vec<_>=v.iter().map(|x|mae(x)).collect();
 let mses:Vec<_>=v.iter().map(|x|mse(x)).collect();
 let ss:Vec<_>=v.iter().zip(&means).map(|(x,m)|x.iter().map(|z|(z-m)*(z-m)).sum::<f64>()).collect();
 let mut cor=vec![];let mut cov=vec![];let mut acc=vec![];
 for i in 0..ids.len(){for j in i+1..ids.len(){
 let cross=v[i].iter().zip(&v[j]).map(|(a,b)|(a-means[i])*(b-means[j])).sum::<f64>();
 let c=cross/(n-1) as f64;let r=if ss[i]>0.0&&ss[j]>0.0{cross/(ss[i]*ss[j]).sqrt()}else{f64::NAN};
 let a=v[i].iter().zip(&v[j]).map(|(a,b)|((a+b)/2.0).abs()).sum::<f64>()/n as f64;
 cor.push((i,j,r));cov.push((i,j,c));acc.push((i,j,a));
 writeln!(pairs,"{t},{h},{},{},{},{},{n},{r:.17e},{c:.17e},{a:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",ids[i].0,ids[i].1,ids[j].0,ids[j].1,maes[i],maes[j],mses[i],mses[j]).unwrap();np+=1;
 }}
 let mut selected=vec![];
 for (name,arr,cross) in [("correlation_pair",&cor,false),("covariance_pair",&cov,false),("accuracy_pair",&acc,false),("cross_family_pair",&acc,true)]{
 let (i,j)=select(arr,cross,&ids);selected.push((name,vec![i,j]));
 }
 let first=(0..ids.len()).min_by(|&i,&j|maes[i].total_cmp(&maes[j]).then(i.cmp(&j))).unwrap();
 let mut greedy=vec![first];let mut sum=v[first].clone();
 while greedy.len()<8{
 let size=(greedy.len()+1) as f64;
 let next=(0..ids.len()).filter(|i|!greedy.contains(i)).map(|i|(i,sum.iter().zip(&v[i]).map(|(a,b)|((a+b)/size).abs()).sum::<f64>()/n as f64)).min_by(|a,b|a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))).unwrap().0;
 for (s,x) in sum.iter_mut().zip(&v[next]){*s+=x;}
 greedy.push(next);
 if let Some(name)=match greedy.len(){3=>Some("greedy3"),5=>Some("greedy5"),8=>Some("greedy8"),_=>None}{selected.push((name,greedy.clone()));}
 }
 assert_eq!(selected.len(),7);
 for (name,mut members) in selected{members.sort();let d=members.len();for i in members{writeln!(mem,"{t},{h},{name},{},{},1,{d}",ids[i].0,ids[i].1).unwrap();nm+=1;}}
 }
 pairs.flush().unwrap();mem.flush().unwrap();assert_eq!(nm,240);println!("PASS {np} 70 {nm}");
}
