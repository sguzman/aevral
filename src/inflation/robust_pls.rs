//! C030 M03 fixed two-component PLS1 and Huber ridge.
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn norm(a:&[f64])->f64{dot(a,a).sqrt()}
fn shape(z:&[Vec<f64>],y:&[f64])->Result<(usize,usize),String>{
 if z.is_empty()||z.len()!=y.len()||y.iter().any(|v|!v.is_finite()){return Err("invalid target shape".into());}
 let p=z[0].len();if z.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite())){return Err("invalid feature shape".into());}Ok((z.len(),p))
}
pub struct Model{pub intercept:f64,pub weights:Vec<f64>,pub residual:f64,pub iterations:usize,pub objective:f64,pub diagnostic:f64}
impl Model{pub fn predict(&self,z:&[f64])->f64{assert_eq!(self.weights.len(),z.len());self.intercept+dot(z,&self.weights)}}
pub fn pls2(z:&[Vec<f64>],y:&[f64])->Result<Model,String>{
 let(n,p)=shape(z,y)?;if p<2||n<3{return Err("PLS insufficient dimensions".into());}
 let b=y.iter().sum::<f64>()/n as f64;let mut x=z.to_vec();let mut yc=y.iter().map(|v|v-b).collect::<Vec<_>>();
 let mut ws:Vec<Vec<f64>>=vec![];let mut ps:Vec<Vec<f64>>=vec![];let mut qs=vec![];let mut scores:Vec<Vec<f64>>=vec![];
 let mut min_score=f64::INFINITY;let mut max_score=0.0f64;
 for _ in 0..2 {
  let mut w=(0..p).map(|j|x.iter().zip(&yc).map(|(r,v)|r[j]*v).sum()).collect::<Vec<f64>>();
  let scale=norm(&w);if !scale.is_finite()||scale<=1e-12{return Err("PLS degenerate covariance".into());}for v in &mut w{*v/=scale;}
  let t=x.iter().map(|r|dot(r,&w)).collect::<Vec<_>>();let tt=dot(&t,&t);
  if !tt.is_finite()||tt<=1e-12{return Err("PLS degenerate score".into());}min_score=min_score.min(tt);max_score=max_score.max(tt);
  let loading=(0..p).map(|j|x.iter().zip(&t).map(|(r,v)|r[j]*v).sum::<f64>()/tt).collect::<Vec<_>>();
  let q=dot(&yc,&t)/tt;
  if (dot(&loading,&w)-1.).abs()>1e-9{return Err("PLS loading identity".into());}
  if let Some(t0)=scores.first(){if dot(t0,&t).abs()>1e-9*(norm(t0)*norm(&t)+1.){return Err("PLS score orthogonality".into());}}
  for i in 0..n{for j in 0..p{x[i][j]-=t[i]*loading[j];}yc[i]-=t[i]*q;}
  ws.push(w);ps.push(loading);qs.push(q);scores.push(t);
 }
 let a=dot(&ps[0],&ws[0]);let c=dot(&ps[0],&ws[1]);let d=dot(&ps[1],&ws[0]);let e=dot(&ps[1],&ws[1]);let det=a*e-c*d;
 if !det.is_finite()||det.abs()<1e-10{return Err("PLS singular rotation".into());}
 let u=(e*qs[0]-c*qs[1])/det;let v=(a*qs[1]-d*qs[0])/det;
 let w=(0..p).map(|j|ws[0][j]*u+ws[1][j]*v).collect::<Vec<_>>();
 let mut discrepancy=0.0f64;let mut loss=0.;
 for i in 0..n{let pred=dot(&z[i],&w);let seq=scores[0][i]*qs[0]+scores[1][i]*qs[1];discrepancy=discrepancy.max((pred-seq).abs());loss+=(y[i]-b-pred).powi(2);}
 if discrepancy>1e-9||!loss.is_finite()||w.iter().any(|v|!v.is_finite()){return Err("PLS reconstruction".into());}
 Ok(Model{intercept:b,weights:w,residual:discrepancy,iterations:2,objective:loss/(2.*n as f64),diagnostic:max_score/min_score})
}
fn chol(mut a:Vec<Vec<f64>>,rhs:&[f64])->Result<Vec<f64>,String>{
 let n=a.len();for i in 0..n{for j in 0..=i{let v=a[i][j]-(0..j).map(|k|a[i][k]*a[j][k]).sum::<f64>();if i==j{if !(v>0.&&v.is_finite()){return Err("weighted ridge not SPD".into());}a[i][j]=v.sqrt();}else{a[i][j]=v/a[j][j];}}}
 let mut v=rhs.to_vec();for i in 0..n{v[i]=(v[i]-(0..i).map(|j|a[i][j]*v[j]).sum::<f64>())/a[i][i];}
 for i in (0..n).rev(){v[i]=(v[i]-(i+1..n).map(|j|a[j][i]*v[j]).sum::<f64>())/a[i][i];}if v.iter().any(|v|!v.is_finite()){return Err("weighted ridge nonfinite solve".into());}Ok(v)
}
fn grad(z:&[Vec<f64>],y:&[f64],b:f64,w:&[f64],delta:f64,lambda:f64)->(f64,f64){
 let n=y.len() as f64;let e=z.iter().zip(y).map(|(r,v)|b+dot(r,w)-v).collect::<Vec<_>>();let psi=e.iter().map(|v|v.clamp(-delta,delta)).collect::<Vec<_>>();
 let mut g=(psi.iter().sum::<f64>()/n).abs();for j in 0..w.len(){g=g.max((z.iter().zip(&psi).map(|(r,v)|r[j]*v).sum::<f64>()/n+lambda*w[j]).abs());}
 let obj=e.iter().map(|v|if v.abs()<=delta{v*v/2.}else{delta*(v.abs()-delta/2.)}).sum::<f64>()/n+lambda*dot(w,w)/2.;(g,obj)
}
pub fn huber(z:&[Vec<f64>],y:&[f64],delta:f64,lambda:f64,max_iter:usize)->Result<Model,String>{
 let(n,p)=shape(z,y)?;if !(delta>0.&&delta.is_finite()&&lambda>0.&&lambda.is_finite()){return Err("invalid penalty".into());}
 let nf=n as f64;let mut b=y.iter().sum::<f64>()/nf;let mut w=vec![0.;p];let tol=1e-7*(1.+grad(z,y,b,&w,delta,lambda).0);
 for iteration in 1..=max_iter {
  let a=z.iter().zip(y).map(|(r,v)|{let e=(v-b-dot(r,&w)).abs();if e<=delta{1.}else{delta/e}}).collect::<Vec<_>>();
  let sum=a.iter().sum::<f64>();if !(sum>0.&&sum.is_finite()){return Err("invalid IRLS weights".into());}
  let ym=dot(y,&a)/sum;let xm=(0..p).map(|j|z.iter().zip(&a).map(|(r,v)|r[j]*v).sum::<f64>()/sum).collect::<Vec<_>>();
  let x=z.iter().zip(&a).map(|(r,v)|r.iter().zip(&xm).map(|(x,m)|(x-m)*v.sqrt()).collect::<Vec<_>>()).collect::<Vec<_>>();
  let yy=y.iter().zip(&a).map(|(y,v)|(y-ym)*v.sqrt()).collect::<Vec<_>>();
  let mut bound=1.;
  if p==0{w.clear();}else{
   let dual=p>n;let m=if dual{n}else{p};let mut gram=vec![vec![0.;m];m];let penalty=nf*lambda;
   let trace=x.iter().map(|r|dot(r,r)).sum::<f64>();bound=1.+trace/penalty;
   for i in 0..m{for j in 0..=i{let v=if dual{dot(&x[i],&x[j])}else{x.iter().map(|r|r[i]*r[j]).sum()};gram[i][j]=v;gram[j][i]=v;}gram[i][i]+=penalty;}
   let rhs=if dual{yy}else{(0..p).map(|j|x.iter().zip(&yy).map(|(r,v)|r[j]*v).sum()).collect()};let u=chol(gram,&rhs)?;
   w=if dual{(0..p).map(|j|x.iter().zip(&u).map(|(r,v)|r[j]*v).sum()).collect()}else{u};
  }
  b=ym-dot(&xm,&w);let(g,obj)=grad(z,y,b,&w,delta,lambda);
  if !b.is_finite()||!g.is_finite()||!obj.is_finite(){return Err("nonfinite IRLS result".into());}
  if g<=tol{return Ok(Model{intercept:b,weights:w,residual:g,iterations:iteration,objective:obj,diagnostic:bound});}
 }
 Err("Huber IRLS nonconvergence".into())
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn pls_rank_two(){let x=vec![vec![-1.,-2.],vec![-1.,2.],vec![1.,-2.],vec![1.,2.]];let y=x.iter().map(|r|3.+2.*r[0]-r[1]).collect::<Vec<_>>();let m=pls2(&x,&y).unwrap();assert!((m.weights[0]-2.).abs()<1e-10);assert!((m.weights[1]+1.).abs()<1e-10);assert!(m.objective<1e-20);}
 #[test]fn pls_degenerate(){assert!(pls2(&vec![vec![1.,1.];4],&[1.,2.,3.,4.]).is_err());}
 #[test]fn huber_location(){let x=vec![vec![];5];let m=huber(&x,&[0.,0.,0.,0.,10.],0.1,1.,200).unwrap();assert!((m.intercept-0.025).abs()<1e-6);}
 #[test]fn huber_outlier(){let x=vec![vec![-1.],vec![0.],vec![1.],vec![2.]];let m=huber(&x,&[-0.1,0.,0.1,20.],0.1,1.,200).unwrap();assert!(m.weights[0].abs()<0.2);assert!(m.residual<1e-6);}
 #[test]fn huber_guards(){let x=vec![vec![1.]];assert!(huber(&x,&[0.],0.,1.,200).is_err());assert!(huber(&x,&[0.],0.1,1.,0).is_err());assert!(huber(&vec![vec![f64::NAN]],&[0.],0.1,1.,200).is_err());}
 #[test]fn huber_dual(){let x=vec![vec![-1.;3],vec![1.;3]];let m=huber(&x,&[-0.02,0.02],0.1,1.,200).unwrap();for v in m.weights{assert!((v-0.005).abs()<1e-10);}}
}
