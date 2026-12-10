//! Squared-loss gradient boosting with fixed shrinkage and CART weak learners.
use crate::cart::Tree;
pub struct Boost{pub intercept:f64,pub eta:f64,pub trees:Vec<Tree>,pub losses:Vec<f64>}
impl Boost{
 pub fn fit(x:&[Vec<f64>],y:&[f64],depth:usize,rounds:usize,eta:f64)->Result<Self,String>{
  if x.is_empty()||x.len()!=y.len()||rounds==0||!eta.is_finite()||eta<=0.||eta>1.||y.iter().any(|v|!v.is_finite()){return Err("invalid boosting input".into());}
  let intercept=y.iter().sum::<f64>()/y.len() as f64;let mut pred=vec![intercept;y.len()];let mut trees=Vec::new();let mut losses=vec![y.iter().zip(&pred).map(|(a,b)|(a-b).powi(2)).sum::<f64>()];
  for _ in 0..rounds{let residual=y.iter().zip(&pred).map(|(a,b)|a-b).collect::<Vec<_>>();let tree=Tree::fit(x,&residual,depth,12)?;
   for (p,r) in pred.iter_mut().zip(x){*p+=eta*tree.predict(r);}
   let loss=y.iter().zip(&pred).map(|(a,b)|(a-b).powi(2)).sum::<f64>();let previous=*losses.last().unwrap();
   if !loss.is_finite()||loss>previous+1e-10*previous.max(1.){return Err("training SSE increased".into());}
   losses.push(loss);trees.push(tree);
  }
  Ok(Self{intercept,eta,trees,losses})
 }
 pub fn predict(&self,row:&[f64])->f64{self.trees.iter().fold(self.intercept,|v,t|v+self.eta*t.predict(row))}
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn constant_target(){let x=vec![vec![1.];30];let y=vec![2.;30];let m=Boost::fit(&x,&y,1,16,0.1).unwrap();assert_eq!(m.predict(&[5.]),2.);assert_eq!(m.losses,vec![0.;17]);}
 #[test]fn one_round_shrinkage(){let x=(0..24).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..24).map(|i|if i<12{0.}else{2.}).collect::<Vec<_>>();let m=Boost::fit(&x,&y,1,1,0.1).unwrap();assert!((m.predict(&[0.])-0.9).abs()<1e-12);assert!((m.predict(&[23.])-1.1).abs()<1e-12);assert!((m.losses[1]-24.*0.81).abs()<1e-12);}
 #[test]fn monotone_and_fixed_rounds(){let x=(0..60).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..60).map(|i|(i%20) as f64).collect::<Vec<_>>();let m=Boost::fit(&x,&y,2,32,0.05).unwrap();assert_eq!(m.trees.len(),32);assert_eq!(m.losses.len(),33);assert!(m.losses.windows(2).all(|v|v[1]<=v[0]+1e-10));}
 #[test]fn invalid_rate(){assert!(Boost::fit(&vec![vec![1.];24],&vec![0.;24],1,16,0.).is_err());}
}
