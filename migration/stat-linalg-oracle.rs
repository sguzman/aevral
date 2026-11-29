#[path="../src/features/tournament/kernel_linalg.rs"] mod kernel_linalg;
use kernel_linalg::Cholesky;
const D:usize=80;const Y:usize=24;const P:usize=D+1;const WIDTH:usize=P+Y;
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/linear.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 for n in [2,3,4]{
  let a:Vec<f64>=(0..n*n).map(|i|if i/n==i%n{4.}else{0.5}).collect();
  let b:Vec<_>=(0..n).map(|i|i as f64+1.).collect();
  let c=Cholesky::factor(&a,n).unwrap();row(&format!("chol-{n}-forward"),&c.forward(&b).unwrap());row(&format!("chol-{n}-solve"),&c.solve(&b).unwrap());
 }
 row("chol-invalid",&[Cholesky::factor(&[1.,2.,2.,1.],2).is_err() as u8 as f64,Cholesky::factor(&[1.,0.,1.,2.],2).is_err() as u8 as f64,Cholesky::factor(&[0.],1).is_err() as u8 as f64,Cholesky::factor(&[1.],0).is_err() as u8 as f64]);
 let mut q=Qr::new();
 for j in 0..D{for sign in [-1.,1.]{let mut x=[0.;D];x[j]=sign;let y=std::array::from_fn(|k|3.+sign*(j+1)as f64*(k+1)as f64/100.);q.observation(&x,&y);}}
 let x=std::array::from_fn(|j|((j%7)as f64-3.)/8.);
 for (i,lambda) in [0.,1e-6,1e-4,1e-3,1e-2,0.1,1.].into_iter().enumerate(){
  let (beta,rank,ratio)=q.ridge(lambda).solve().unwrap();row(&format!("qr-{i}-rank"),&[rank as f64,ratio]);row(&format!("qr-{i}-beta"),&beta.iter().flatten().copied().collect::<Vec<_>>());
  let m=Linear{beta,mean:10.,sd:2.};row(&format!("qr-{i}-predict"),&m.normalized(&x).map(|v|v*2.+10.));
 }
}
