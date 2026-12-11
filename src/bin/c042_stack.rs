use std::{collections::BTreeMap,fs,io::{BufWriter,Write},path::Path};
type Key=Vec<String>;
fn rows(p:&Path)->Vec<Key>{fs::read_to_string(p).unwrap().lines().skip(1).map(|s|s.split(',').map(str::to_owned).collect()).collect()}
fn mean(v:&[f64])->f64{v.iter().sum::<f64>()/v.len() as f64}
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn project(v:&[f64])->Vec<f64>{let mut q=v.to_vec();q.sort_by(|a,b|b.total_cmp(a));let mut sum=0.;let mut theta=0.;for(i,x)in q.iter().enumerate(){sum+=x;let t=(sum-1.)/(i+1)as f64;if *x>t{theta=t;}}v.iter().map(|x|(x-theta).max(0.)).collect()}
fn kkt(w:&[f64],g:&[f64])->f64{let mu=mean(&w.iter().zip(g).filter(|(x,_)|**x>1e-12).map(|(_,x)|*x).collect::<Vec<_>>());w.iter().zip(g).map(|(x,y)|if *x>1e-12{(y-mu).abs()}else{(mu-y).max(0.)}).fold(0.,f64::max)}
struct Fit{w:Vec<f64>,it:usize,scale:f64,obj:f64,res:f64,kkt:f64,ok:bool}
fn fit(e:&[Vec<f64>],lambda:f64)->Fit{
 let n=e.len()as f64;let k=e[0].len();let u=1./k as f64;let mut w=vec![u;k];
 let scale=(e.iter().map(|r|(r.iter().sum::<f64>()*u).powi(2)).sum::<f64>()/n).max(1e-12);
 let l=2.*(e.iter().flatten().map(|v|v*v).sum::<f64>()/(n*scale)+lambda*k as f64);
 let mut q=vec![vec![0.;k];k];for i in 0..k{for j in 0..k{q[i][j]=e.iter().map(|r|r[i]*r[j]).sum::<f64>()/(n*scale);}}
 let grad=|w:&[f64]|->Vec<f64>{(0..k).map(|i|2.*(dot(&q[i],w)+lambda*k as f64*(w[i]-u))).collect()};
 let mut it=0;let(mut res,mut cert);loop{let g=grad(&w);let next=project(&w.iter().zip(&g).map(|(a,b)|a-b/l).collect::<Vec<_>>());res=w.iter().zip(&next).map(|(a,b)|(a-b).abs()).fold(0.,f64::max);cert=kkt(&w,&g);if (res<=1e-10&&cert<=1e-7)||it==100000{break}w=next;it+=1;}
 let obj=e.iter().map(|r|dot(r,&w).powi(2)).sum::<f64>()/(n*scale)+lambda*k as f64*w.iter().map(|x|(x-u).powi(2)).sum::<f64>();
 let ok=res<=1e-10&&cert<=1e-7&&(w.iter().sum::<f64>()-1.).abs()<=1e-12&&w.iter().all(|x|*x>=0.&&x.is_finite());
 Fit{w,it,scale,obj,res,kkt:cert,ok}
}
fn main(){
 let a:Vec<_>=std::env::args().collect();assert_eq!(a.len(),4);let lock=Path::new(&a[2]);let out=Path::new(&a[3]);fs::create_dir_all(out).unwrap();
 let mut errors=BTreeMap::<Key,(String,f64)>::new();for r in rows(Path::new(&a[1])){assert_eq!(r.len(),8);assert!(r[6].as_str()<"2021-01-01");let x=r[7].parse::<f64>().unwrap();assert!(x.is_finite());assert!(errors.insert(r[..6].to_vec(),(r[6].clone(),x)).is_none());}
 let mut pools=BTreeMap::<Key,BTreeMap<String,Vec<String>>>::new();for r in rows(&lock.join("pools.csv")){assert_eq!(r[5],"1");pools.entry(r[..3].to_vec()).or_default().entry(r[3].clone()).or_default().push(r[4].clone());}
 assert_eq!(pools.len(),20);let mut keys=BTreeMap::<Key,Vec<Key>>::new();for r in rows(&lock.join("fit-keys.csv")){keys.entry(r[..4].to_vec()).or_default().push(r[4..].to_vec());}
 let schedules=rows(&lock.join("schedule.csv"));let mut fw=BufWriter::new(fs::File::create(out.join("fits.csv")).unwrap());let mut ww=BufWriter::new(fs::File::create(out.join("weights.csv")).unwrap());let mut sw=BufWriter::new(fs::File::create(out.join("selected.csv")).unwrap());
 writeln!(fw,"target,horizon,pool,fit_id,lambda,train_n,validation_n,iterations,scale,objective,residual,kkt,validation_sum_abs,status").unwrap();
 writeln!(ww,"target,horizon,pool,fit_id,lambda,family,weight").unwrap();writeln!(sw,"target,horizon,pool,lambda,validation_n,validation_mae,status").unwrap();
 let ladder=[0.01,0.1,1.,10.,100.];let(mut attempts,mut passed,mut finals)=(0,0,0);
 for (p,m) in pools{let t=&p[0];let h=&p[1];let pool=&p[2];let names:Vec<_>=m.keys().collect();
 let matrix=|fit_id:&str,role:&str,cutoff:&str|->Vec<Vec<f64>>{let kk=vec![t.clone(),h.clone(),fit_id.into(),role.into()];keys.get(&kk).map(|rr|rr.iter().map(|r|{if role=="train"{assert!(r[2].as_str()<cutoff&&format!("{}-01",r[1]).as_str()<cutoff);}m.iter().map(|(f,recipes)|mean(&recipes.iter().map(|recipe|{let key=vec![t.clone(),h.clone(),f.clone(),recipe.clone(),r[0].clone(),r[1].clone()];let(d,v)=&errors[&key];assert_eq!(d,&r[2]);*v}).collect::<Vec<_>>())).collect()}).collect()).unwrap_or_default()};
 let mut sums=[0.;5];let mut vn=0;let mut all_ok=true;
 let mut run=|id:&str,cutoff:&str,lambda:f64,nt:usize,nv:usize|->(bool,f64){let e=matrix(id,"train",cutoff);let v=matrix(id,"validation",cutoff);assert_eq!(e.len(),nt);assert_eq!(v.len(),nv);assert!(nt>=24);let f=fit(&e,lambda);let loss=v.iter().map(|r|dot(r,&f.w).abs()).sum::<f64>();let status=if f.ok{"passed"}else{"failed"};attempts+=1;if f.ok{passed+=1;}
 writeln!(fw,"{t},{h},{pool},{id},{lambda},{nt},{nv},{},{:.17e},{:.17e},{:.17e},{:.17e},{loss:.17e},{status}",f.it,f.scale,f.obj,f.res,f.kkt).unwrap();for(name,x)in names.iter().zip(&f.w){writeln!(ww,"{t},{h},{pool},{id},{lambda},{name},{x:.17e}").unwrap();}(f.ok,loss)};
 for r in schedules.iter().filter(|r|r[0]==*t&&r[1]==*h&&r[2]!="FINAL"&&r[6]=="eligible"){let nt=r[4].parse().unwrap();let nv:usize=r[5].parse().unwrap();vn+=nv;for(i,&l)in ladder.iter().enumerate(){let(ok,loss)=run(&r[2],&r[3],l,nt,nv);all_ok&=ok;sums[i]+=loss;}}
 assert!(vn>0);if !all_ok{writeln!(sw,"{t},{h},{pool},,{vn},,inner_failed").unwrap();continue;}
 let best=sums.iter().map(|s|s/vn as f64).fold(f64::INFINITY,f64::min);let i=(0..5).rev().find(|&i|sums[i]/vn as f64<=best+1e-12).unwrap();let l=ladder[i];let r=schedules.iter().find(|r|r[0]==*t&&r[1]==*h&&r[2]=="FINAL").unwrap();
 let(ok,_)=run("FINAL",&r[3],l,r[4].parse().unwrap(),0);if ok{finals+=1;}writeln!(sw,"{t},{h},{pool},{l},{vn},{:.17e},{}",sums[i]/vn as f64,if ok{"passed"}else{"final_failed"}).unwrap();
 }
 fw.flush().unwrap();ww.flush().unwrap();sw.flush().unwrap();assert!(attempts<=180);println!("PASS {attempts} {passed} {finals}");
}
