//! Conditional Gaussian VAR(1) posterior mean with fixed zero-centred coefficient prior.
use crate::regularized::RidgeSystem;
pub struct Var{pub means:Vec<f64>,pub scales:Vec<f64>,pub intercept:Vec<f64>,pub transition:Vec<Vec<f64>>,pub pairs:usize,pub max_residual:f64,pub norm_bound:f64}
impl Var{
 pub fn fit(rows:&[Vec<f64>],months:&[i32],lambda:f64)->Result<Self,String>{
  let n=rows.len();if n<25||months.len()!=n||months.windows(2).any(|w|w[1]<=w[0])||!lambda.is_finite()||lambda<=0.{return Err("invalid VAR calendar or prior".into());}
  let p=rows[0].len();if p==0||rows.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite())){return Err("invalid state matrix".into());}
  let nf=n as f64;
  let means=(0..p).map(|j|rows.iter().map(|r|r[j]).sum::<f64>()/nf).collect::<Vec<_>>();
  let scales=(0..p).map(|j|(rows.iter().map(|r|(r[j]-means[j]).powi(2)).sum::<f64>()/nf).sqrt()).collect::<Vec<_>>();
  if scales.iter().any(|v|!v.is_finite()||*v<=1e-12){return Err("constant state dimension".into());}
  let z=rows.iter().map(|r|(0..p).map(|j|(r[j]-means[j])/scales[j]).collect::<Vec<_>>()).collect::<Vec<_>>();
  let pairs=(1..n).filter(|i|months[*i]==months[*i-1]+1).collect::<Vec<_>>();
  if pairs.len()<24{return Err("insufficient consecutive state pairs".into());}
  let m=pairs.len() as f64;let xm=(0..p).map(|j|pairs.iter().map(|i|z[*i-1][j]).sum::<f64>()/m).collect::<Vec<_>>();
  let x=pairs.iter().map(|i|(0..p).map(|j|z[*i-1][j]-xm[j]).collect::<Vec<_>>()).collect::<Vec<_>>();
  let mut intercept=vec![];let mut transition=vec![];let mut max_residual=0.0f64;
  for j in 0..p{
   let y=pairs.iter().map(|i|z[*i][j]).collect::<Vec<_>>();
   let model=RidgeSystem::new(&x,&y)?.fit(lambda)?;
   let b=model.intercept-model.weights.iter().zip(&xm).map(|(w,v)|w*v).sum::<f64>();
   if !b.is_finite(){return Err("nonfinite VAR intercept".into());}
   intercept.push(b);max_residual=max_residual.max(model.residual);transition.push(model.weights);
  }
  let norm_bound=transition.iter().map(|r|r.iter().map(|v|v.abs()).sum::<f64>()).fold(0.0f64,f64::max);
  Ok(Self{means,scales,intercept,transition,pairs:pairs.len(),max_residual,norm_bound})
 }
 pub fn forecast(&self,row:&[f64],steps:usize,target:usize)->Result<f64,String>{
  let p=self.means.len();if row.len()!=p||target>=p||steps==0||steps>25||row.iter().any(|v|!v.is_finite()){return Err("invalid VAR prediction input".into());}
  let mut z=(0..p).map(|j|(row[j]-self.means[j])/self.scales[j]).collect::<Vec<_>>();
  for _ in 0..steps{
   z=self.transition.iter().zip(&self.intercept).map(|(a,b)|b+a.iter().zip(&z).map(|(v,w)|v*w).sum::<f64>()).collect();
   if z.iter().any(|v|!v.is_finite()||v.abs()>1e6){return Err("unstable VAR recursion".into());}
  }
  let y=self.means[target]+self.scales[target]*z[target];if !y.is_finite(){return Err("nonfinite forecast".into());}Ok(y)
 }
}
pub fn steps(h:usize)->usize{assert!([1,3,6,12,24].contains(&h));h+1}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn horizon_mapping(){assert_eq!(steps(1),2);assert_eq!(steps(24),25);}
 #[test]fn recursive_affine(){let v=Var{means:vec![10.,0.],scales:vec![2.,1.],intercept:vec![1.,0.],transition:vec![vec![0.5,0.],vec![0.,0.]],pairs:30,max_residual:0.,norm_bound:0.5};assert!((v.forecast(&[10.,0.],2,0).unwrap()-13.).abs()<1e-12);}
 #[test]fn fit_regularized(){let rows=(0..50).map(|i|vec![(i as f64*0.3).sin(),(i as f64*0.3).cos()]).collect::<Vec<_>>();let months=(0..50).collect::<Vec<_>>();let v=Var::fit(&rows,&months,0.1).unwrap();assert_eq!(v.pairs,49);assert!(v.max_residual<1e-8);assert!(v.forecast(&rows[49],25,1).unwrap().is_finite());}
 #[test]fn skip_gap(){let rows=(0..50).map(|i|vec![(i as f64*0.3).sin()]).collect::<Vec<_>>();let months=(0..50).map(|i|if i>=25{i+1}else{i}).collect::<Vec<_>>();assert_eq!(Var::fit(&rows,&months,1.).unwrap().pairs,48);}
 #[test]fn reject_explosion(){let v=Var{means:vec![0.],scales:vec![1.],intercept:vec![0.],transition:vec![vec![100.]],pairs:30,max_residual:0.,norm_bound:100.};assert!(v.forecast(&[1.],25,0).is_err());}
}
