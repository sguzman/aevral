use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const DEV:i64=1704067200;
const F22:i64=1640995200;
const F23:i64=1672531200;
const SY:[&str;2]=["BTCUSDT","ETHUSDT"];
const H:[i64;3]=[1,6,24];
const T:[&str;3]=["rv","quote","trades"];
#[derive(Clone)]struct Row{o:i64,x:[f64;20],p:[f64;3],y:[f64;3]}
fn trans(v:f64,t:usize)->f64{if t==0{v.max(1e-12).ln()}else{v.ln_1p()}}
fn inv(v:f64,t:usize)->f64{assert!(v.is_finite());if t==0{v.exp().max(1e-12)}else{v.exp_m1().max(0.)}}
fn bucket(o:i64)->usize{(o/3600%24+24*((o/86400+3)%7)) as usize}
fn read(p:&str)->Vec<Vec<Row>>{
 let mut groups=vec![Vec::new();18];
 for (i,l) in BufReader::new(File::open(p).unwrap()).lines().enumerate(){if i==0{continue}let l=l.unwrap();let a:Vec<_>=l.split(',').collect();assert_eq!(a.len(),26);
 let s=SY.iter().position(|x|*x==a[0]).unwrap();let h:i64=a[2].parse().unwrap();let Some(j)=H.iter().position(|v|*v==h) else{continue};let o:i64=a[3].parse().unwrap();
 let train=match a[1]{"train"=>true,"development"=>false,_=>panic!()};
 assert!(if train{o+h*3600<DEV}else{o>=DEV});
 let mut x=[0.;20];for k in 0..4 {let q=6+4*k;x[4*k]=a[q].parse().unwrap();x[4*k+1]=trans(a[q+1].parse().unwrap(),0);x[4*k+2]=trans(a[q+2].parse().unwrap(),1);x[4*k+3]=trans(a[q+3].parse::<u64>().unwrap() as f64,2);}
 let u=(o/3600%24) as f64*std::f64::consts::TAU/24.;let v=((o/86400+3)%7) as f64*std::f64::consts::TAU/7.;x[16..].copy_from_slice(&[u.sin(),u.cos(),v.sin(),v.cos()]);
 let p=[a[7].parse().unwrap(),a[8].parse().unwrap(),a[9].parse::<u64>().unwrap() as f64];
 let y=if train{[trans(a[23].parse().unwrap(),0),trans(a[24].parse().unwrap(),1),trans(a[25].parse::<u64>().unwrap() as f64,2)]}else{assert!(a[22..].iter().all(|v|*v=="0"));[0.;3]};
 groups[s*9+j*3+if train{0}else{1}].push(Row{o,x,p,y});
 }groups
}
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let n=b.len();for i in 0..n {let k=(i..n).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();a.swap(i,k);b.swap(i,k);let v=a[i][i];assert!(v.abs()>1e-14);
 for j in i..n {a[i][j]/=v}b[i]/=v;
 for k in 0..n {if k==i{continue}let v=a[k][i];for j in i..n{let z=a[i][j];a[k][j]-=v*z}let z=b[i];b[k]-=v*z}
 }b
}
fn predict(tr:&[Row],ev:&[Row],h:i64,t:usize)->Vec<[f64;3]>{
 let n=tr.len() as f64;assert!(n>0.);
 let mut means=[0.;20];let mut sd=[0.;20];
 for j in 0..20 {means[j]=tr.iter().map(|r|r.x[j]).sum::<f64>()/n;
 if tr.iter().all(|r|r.x[j]==tr[0].x[j]){means[j]=tr[0].x[j]}else{sd[j]=(tr.iter().map(|r|(r.x[j]-means[j]).powi(2)).sum::<f64>()/n).sqrt()}}
 let global=tr.iter().map(|r|r.y[t]).sum::<f64>()/n;let mut sums=[0.;168];let mut cnt=[0usize;168];
 for r in tr {let b=bucket(r.o);sums[b]+=r.y[t];cnt[b]+=1}
 let mut season=[0.;168];for b in 0..168{season[b]=(sums[b]+24.*global)/(cnt[b] as f64+24.)}
 let mut g=vec![vec![0.;21];21];let mut rhs=vec![0.;21];
 let feat=|r:&Row|{let mut x=[1.;21];for j in 0..20{x[j+1]=if sd[j]==0.{0.}else{(r.x[j]-means[j])/sd[j]}}x};
 for r in tr {let x=feat(r);let y=r.y[t]-if t>0{season[bucket(r.o)]}else{0.};
 for j in 0..21 {rhs[j]+=x[j]*y;for k in 0..21{g[j][k]+=x[j]*x[k]}}}
 for j in 0..21 {rhs[j]/=n;for k in 0..21{g[j][k]/=n}if j>0{g[j][j]+=0.1}}
 let b=solve(g,rhs);
 ev.iter().map(|r|{let x=feat(r);let z=x.iter().zip(&b).map(|(x,b)|x*b).sum::<f64>()+if t>0{season[bucket(r.o)]}else{0.};
 [trans(r.p[t]*h as f64,t),season[bucket(r.o)],z]}).collect()
}
fn stack(z:&[[f64;3]],y:&[f64])->[f64;3]{
 let n=y.len() as f64;assert!(n>0.);let mut g=[[0.;3];3];let mut b=[0.;3];
 for (x,y) in z.iter().zip(y){for i in 0..3{b[i]+=x[i]*y/n;for j in 0..3{g[i][j]+=x[i]*x[j]/n}}}
 for i in 0..3{g[i][i]+=0.1;b[i]+=0.1/3.}
 let mut best=[0.;3];let mut loss=f64::INFINITY;
 for mask in 1..8 {let ids:Vec<_>=(0..3).filter(|i|mask&(1<<i)!=0).collect();let m=ids.len();let mut a=vec![vec![0.;m+1];m+1];let mut v=vec![0.;m+1];v[m]=1.;
 for (i,&u) in ids.iter().enumerate(){v[i]=b[u];a[i][m]=1.;a[m][i]=1.;for(j,&w)in ids.iter().enumerate(){a[i][j]=g[u][w]}}
 let sol=solve(a,v);if sol[..m].iter().any(|x|*x<0.){continue}let mut w=[0.;3];for(i,&u)in ids.iter().enumerate(){w[u]=sol[i]}
 let obj=z.iter().zip(y).map(|(x,y)|{let e=x.iter().zip(w).map(|(a,b)|a*b).sum::<f64>()-y;e*e/n}).sum::<f64>()+0.1*w.iter().map(|v|(v-1./3.).powi(2)).sum::<f64>();
 if obj<loss {loss=obj;best=w}
 }assert!(loss.is_finite());best
}
fn main(){let a:Vec<_>=env::args().collect();if a.get(1).map(String::as_str)==Some("--selftest"){let w=stack(&[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],&[1.,0.,0.]);assert!((w.iter().sum::<f64>()-1.).abs()<1e-12);println!("PASS_C057_RUST_SYNTHETIC");return}
 assert_eq!(a.len(),3);let groups=read(&a[1]);let mut f=BufWriter::new(File::create(format!("{}/forecasts.csv",a[2])).unwrap());let mut w=BufWriter::new(File::create(format!("{}/weights.csv",a[2])).unwrap());let mut oof=BufWriter::new(File::create(format!("{}/oof.csv",a[2])).unwrap());
 writeln!(f,"symbol,horizon_hours,target,origin_epoch,base1,base2,base3,equal,stack").unwrap();writeln!(w,"symbol,horizon_hours,target,n,weight1,weight2,weight3").unwrap();writeln!(oof,"symbol,horizon_hours,target,origin_epoch,fold,base1,base2,base3").unwrap();
 for (s,sym) in SY.iter().enumerate(){for (j,h) in H.iter().enumerate(){let tr=&groups[s*9+j*3];let dev=&groups[s*9+j*3+1];for (t,tar) in T.iter().enumerate(){
 let mut zz=Vec::new();let mut yy=Vec::new();
 for (lo,hi) in [(F22,F23),(F23,DEV)] {let train:Vec<_>=tr.iter().filter(|r|r.o+h*3600<lo).cloned().collect();let val:Vec<_>=tr.iter().filter(|r|r.o>=lo&&r.o+h*3600<hi).cloned().collect();assert!(!val.is_empty());
 let p=predict(&train,&val,*h,t);for(r,z)in val.iter().zip(p){writeln!(oof,"{sym},{h},{tar},{},{lo},{:.17e},{:.17e},{:.17e}",r.o,z[0],z[1],z[2]).unwrap();zz.push(z);yy.push(r.y[t]);}}
 let weights=stack(&zz,&yy);writeln!(w,"{sym},{h},{tar},{},{:.17e},{:.17e},{:.17e}",yy.len(),weights[0],weights[1],weights[2]).unwrap();
 let train:Vec<_>=tr.iter().filter(|r|r.o+*h*3600<DEV).cloned().collect();let p=predict(&train,dev,*h,t);
 for(r,z)in dev.iter().zip(p){let eq=z.iter().sum::<f64>()/3.;let st=z.iter().zip(weights).map(|(a,b)|a*b).sum::<f64>();for v in [z[0],z[1],z[2],eq,st]{assert!(inv(v,t).is_finite())}
 writeln!(f,"{sym},{h},{tar},{},{:.17e},{:.17e},{:.17e},{eq:.17e},{st:.17e}",r.o,z[0],z[1],z[2]).unwrap();}
 }}}
 println!("PASS_C057_FORECAST 54 54 18 zero assessment");
}
