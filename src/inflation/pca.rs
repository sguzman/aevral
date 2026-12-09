//! Deterministic dual PCA, cyclic Jacobi eigensolver, train-only projection.
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn norm(a:&[f64])->f64{dot(a,a).sqrt()}
pub struct Pca{pub eigenvalues:Vec<f64>,pub loadings:Vec<Vec<f64>>,pub rank:usize,pub trace:f64,pub sweeps:usize,pub eigen_residual:f64,pub orthogonality:f64}
impl Pca{
 pub fn project(&self,row:&[f64],k:usize)->Vec<f64>{
  (0..k).map(|j|dot(row,&self.loadings[j])/self.eigenvalues[j].sqrt()).collect()
 }
}
pub fn fit(z:&[Vec<f64>],k:usize)->Result<Pca,String>{
 let n=z.len();if n<2||k==0||k>=n{return Err("invalid PCA dimensions".into());}
 let p=z[0].len();if p<k||z.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite())){return Err("invalid PCA input".into());}
 let nf=n as f64;
 for j in 0..p{if (z.iter().map(|r|r[j]).sum::<f64>()/nf).abs()>1e-9{return Err("noncentered PCA input".into());}}
 let mut g=vec![vec![0.;n];n];for i in 0..n{for j in 0..=i{let v=dot(&z[i],&z[j])/nf;g[i][j]=v;g[j][i]=v;}}
 let trace=(0..n).map(|i|g[i][i]).sum::<f64>();if !(trace>0.&&trace.is_finite()){return Err("zero or invalid trace".into());}
 let scale=(0..n).map(|i|g[i][i].abs()).fold(1.0f64,f64::max);
 let tol=1e-12*scale;let mut a=g.clone();let mut u=vec![vec![0.;n];n];for i in 0..n{u[i][i]=1.;}
 let mut sweeps=0;let mut converged=false;
 for sweep in 0..=40{
  let mut off=0.0f64;for i in 0..n{for j in 0..i{off=off.max(a[i][j].abs());}}
  sweeps=sweep;if off<=tol{converged=true;break;}if sweep==40{break;}
  for i in 0..n{for j in i+1..n{
   let v=a[i][j];if v.abs()<=tol/10.{continue;}
   let tau=(a[j][j]-a[i][i])/(2.*v);
   let t=if tau>=0.{1.}else{-1.}/(tau.abs()+tau.hypot(1.));
   let c=1./(1.+t*t).sqrt();let s=t*c;
   let di=a[i][i];let dj=a[j][j];a[i][i]=di-t*v;a[j][j]=dj+t*v;a[i][j]=0.;a[j][i]=0.;
   for l in 0..n{if l!=i&&l!=j{let x=a[l][i];let y=a[l][j];let x1=c*x-s*y;let y1=s*x+c*y;a[l][i]=x1;a[i][l]=x1;a[l][j]=y1;a[j][l]=y1;}}
   for row in &mut u{let x=row[i];let y=row[j];row[i]=c*x-s*y;row[j]=s*x+c*y;}
  }}
 }
 if !converged{return Err("Jacobi nonconvergence".into());}
 let mut order=(0..n).collect::<Vec<_>>();order.sort_by(|i,j|a[*j][*j].total_cmp(&a[*i][*i]).then(i.cmp(j)));
 let eig=order.iter().map(|i|a[*i][*i]).collect::<Vec<_>>();
 let pos_tol=1e-10*eig[0].max(1.);if eig.iter().any(|v|!v.is_finite()||*v< -pos_tol){return Err("invalid spectrum".into());}
 let rank=eig.iter().filter(|v|**v>pos_tol).count();if rank<k{return Err("insufficient PCA rank".into());}
 let mut residual=0.0f64;let mut orth=0.0f64;let mut loads:Vec<Vec<f64>>=vec![];
 for j in 0..k{
  let uj=u.iter().map(|r|r[order[j]]).collect::<Vec<_>>();
  let err=g.iter().zip(&uj).map(|(r,v)|(dot(r,&uj)-eig[j]*v).powi(2)).sum::<f64>().sqrt()/eig[0].max(1.);
  residual=residual.max(err);
  let mut l=(0..p).map(|i|z.iter().zip(&uj).map(|(r,v)|r[i]*v).sum::<f64>()/(nf*eig[j]).sqrt()).collect::<Vec<_>>();
  let mut pivot=0;for i in 1..p{if l[i].abs()>l[pivot].abs(){pivot=i;}}if l[pivot]<0.{for v in &mut l{*v = -*v;}}
  orth=orth.max((dot(&l,&l)-1.).abs());for other in &loads{orth=orth.max(dot(&l,other).abs());}
  let projected=z.iter().map(|r|dot(r,&l)).collect::<Vec<_>>();
  let reconstruction=(0..p).map(|i|(z.iter().zip(&projected).map(|(r,v)|r[i]*v).sum::<f64>()/nf-eig[j]*l[i]).powi(2)).sum::<f64>().sqrt()/eig[0].max(1.);
  residual=residual.max(reconstruction);loads.push(l);
 }
 if residual>1e-8||orth>1e-8{return Err(format!("PCA residual {residual} orthogonality {orth}"));}
 if (eig.iter().sum::<f64>()-trace).abs()>1e-8*trace{return Err("trace mismatch".into());}
 Ok(Pca{eigenvalues:eig,loadings:loads,rank,trace,sweeps,eigen_residual:residual,orthogonality:orth})
}
#[cfg(test)]mod tests{use super::*;
 #[test]fn known_spectrum(){let z=vec![vec![-2.,-1.],vec![-2.,1.],vec![2.,-1.],vec![2.,1.]];let m=fit(&z,2).unwrap();assert!((m.eigenvalues[0]-4.).abs()<1e-9);assert!((m.eigenvalues[1]-1.).abs()<1e-9);assert_eq!(m.rank,2);for j in 0..2{assert!((z.iter().map(|r|m.project(r,2)[j].powi(2)).sum::<f64>()/4.-1.).abs()<1e-9);}}
 #[test]fn rotated_covariance(){let z=vec![vec![-3.,-1.],vec![-1.,-3.],vec![1.,3.],vec![3.,1.]];let m=fit(&z,2).unwrap();assert!((m.eigenvalues[0]-8.).abs()<1e-9);assert!((m.eigenvalues[1]-2.).abs()<1e-9);assert!(m.orthogonality<1e-9);}
 #[test]fn degenerate_rank(){assert!(fit(&vec![vec![-1.,-1.],vec![0.,0.],vec![1.,1.]],2).is_err());}
 #[test]fn noncentered(){assert!(fit(&vec![vec![1.],vec![2.],vec![3.]],1).is_err());}
 #[test]fn frozen_projection(){let z=vec![vec![-2.,-1.],vec![-2.,1.],vec![2.,-1.],vec![2.,1.]];let m=fit(&z,2).unwrap();let before=m.project(&[20.,3.],2);let _=m.project(&[999.,999.],2);assert_eq!(before,m.project(&[20.,3.],2));}
}
