use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
fn solve(mut a:Vec<Vec<f64>>,mut b:Vec<f64>)->Vec<f64>{
 let n=b.len();for i in 0..n{let k=(i..n).max_by(|&j,&k|a[j][i].abs().total_cmp(&a[k][i].abs())).unwrap();a.swap(i,k);b.swap(i,k);let v=a[i][i];assert!(v.abs()>1e-14);
 for j in i..n{a[i][j]/=v}b[i]/=v;
 for k in 0..n{if k==i{continue}let v=a[k][i];for j in i..n{let z=a[i][j];a[k][j]-=v*z}let z=b[i];b[k]-=v*z}}
 b
}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),3);let mut x=Vec::new();let mut y=Vec::new();
 for(i,l)in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){if i==0{continue}let l=l.unwrap();let v:Vec<f64>=l.split(',').map(|z|z.parse().unwrap()).collect();assert_eq!(v.len(),21);assert!(v.iter().all(|z|z.is_finite()));x.push(v[..20].to_vec());y.push(v[20]);}
 let n=x.len() as f64;assert!(n>100.);
 let mut m=[0.;20];let mut sd=[0.;20];for j in 0..20{m[j]=x.iter().map(|r|r[j]).sum::<f64>()/n;
 if x.iter().all(|r|r[j]==x[0][j]){m[j]=x[0][j]}else{sd[j]=(x.iter().map(|r|(r[j]-m[j]).powi(2)).sum::<f64>()/n).sqrt()}}
 let mut g=vec![vec![0.;21];21];let mut b=vec![0.;21];
 for(r,y)in x.iter().zip(y){let mut z=[1.;21];for j in 0..20{z[j+1]=if sd[j]==0.{0.}else{(r[j]-m[j])/sd[j]}}
 for j in 0..21{b[j]+=z[j]*y;for k in 0..21{g[j][k]+=z[j]*z[k]}}}
 for j in 0..21{b[j]/=n;for k in 0..21{g[j][k]/=n}if j>0{g[j][j]+=0.1}}
 let w=solve(g,b);let mut f=BufWriter::new(File::create(&a[2]).unwrap());
 writeln!(f,"index,mean,sd,coefficient").unwrap();writeln!(f,"-1,0,1,{:.17e}",w[0]).unwrap();
 for j in 0..20{writeln!(f,"{j},{:.17e},{:.17e},{:.17e}",m[j],sd[j],w[j+1]).unwrap()}
 println!("PASS_C059_TRAIN {} 20",n as usize);
}
