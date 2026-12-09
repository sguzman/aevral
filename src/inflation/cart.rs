//! Deterministic squared-error CART, exact observed-value thresholds.
#[derive(Clone,Debug)]
pub struct Node {pub parent:Option<usize>,pub depth:usize,pub n:usize,pub mean:f64,pub sse:f64,pub split:Option<Split>}
#[derive(Clone,Debug)]
pub struct Split{pub feature:usize,pub threshold:f64,pub gain:f64,pub left:usize,pub right:usize}
pub struct Tree{pub nodes:Vec<Node>}
impl Tree{
 pub fn fit(x:&[Vec<f64>],y:&[f64],depth:usize,leaf:usize)->Result<Self,String>{
  if x.is_empty()||x.len()!=y.len()||leaf==0||depth>8{return Err("invalid tree dimensions".into());}
  let p=x[0].len();if p==0||x.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite()))||y.iter().any(|v|!v.is_finite()){return Err("invalid tree input".into());}
  let mut tree=Self{nodes:vec![]};let ids=(0..x.len()).collect::<Vec<_>>();
  tree.grow(x,y,&ids,None,0,depth,leaf);Ok(tree)
 }
 fn grow(&mut self,x:&[Vec<f64>],y:&[f64],ids:&[usize],parent:Option<usize>,depth:usize,max_depth:usize,leaf:usize)->usize{
  let n=ids.len();let mean=ids.iter().map(|i|y[*i]).sum::<f64>()/n as f64;let sse=ids.iter().map(|i|(y[*i]-mean).powi(2)).sum::<f64>();
  let id=self.nodes.len();self.nodes.push(Node{parent,depth,n,mean,sse,split:None});
  if depth==max_depth||n<2*leaf{return id;}
  let mut best:Option<(usize,f64,f64)>=None;let min_gain=1e-12*sse.max(1.);
  for j in 0..x[0].len(){
   let mut order=ids.to_vec();order.sort_by(|a,b|x[*a][j].total_cmp(&x[*b][j]).then(a.cmp(b)));
   let total=order.iter().map(|i|y[*i]-mean).sum::<f64>();let total_sq=order.iter().map(|i|(y[*i]-mean).powi(2)).sum::<f64>();
   let(mut sum,mut sq)=(0.,0.);
   for k in 1..n{let v=y[order[k-1]]-mean;sum+=v;sq+=v*v;if k<leaf||n-k<leaf||x[order[k-1]][j]>=x[order[k]][j]{continue;}
    let l=(sq-sum*sum/k as f64).max(0.);let r=((total_sq-sq)-(total-sum).powi(2)/(n-k) as f64).max(0.);let gain=sse-l-r;
    if gain>min_gain&&best.as_ref().map_or(true,|b|gain>b.2){best=Some((j,x[order[k-1]][j],gain));}
   }
  }
  if let Some((feature,threshold,gain))=best{
   let (l,r):(Vec<_>,Vec<_>)=ids.iter().copied().partition(|i|x[*i][feature]<=threshold);
   assert!(l.len()>=leaf&&r.len()>=leaf);
   let left=self.grow(x,y,&l,Some(id),depth+1,max_depth,leaf);let right=self.grow(x,y,&r,Some(id),depth+1,max_depth,leaf);
   self.nodes[id].split=Some(Split{feature,threshold,gain,left,right});
  }id
 }
 pub fn predict(&self,x:&[f64])->f64{let mut i=0;loop{let n=&self.nodes[i];if let Some(s)=&n.split{i=if x[s.feature]<=s.threshold{s.left}else{s.right};}else{return n.mean;}}}
 pub fn leaves(&self)->usize{self.nodes.iter().filter(|n|n.split.is_none()).count()}
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn exact_split(){let x=(0..24).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..24).map(|i|if i<12{0.}else{2.}).collect::<Vec<_>>();let t=Tree::fit(&x,&y,3,12).unwrap();assert_eq!(t.nodes.len(),3);assert_eq!(t.nodes[0].split.as_ref().unwrap().threshold,11.);assert_eq!(t.predict(&[11.5]),2.);assert_eq!(t.leaves(),2);}
 #[test]fn lexical_tie(){let x=(0..24).map(|i|vec![i as f64,i as f64]).collect::<Vec<_>>();let y=(0..24).map(|i|i as f64).collect::<Vec<_>>();let t=Tree::fit(&x,&y,1,12).unwrap();assert_eq!(t.nodes[0].split.as_ref().unwrap().feature,0);}
 #[test]fn constant_leaf(){let x=vec![vec![1.];30];let y=vec![2.;30];let t=Tree::fit(&x,&y,3,12).unwrap();assert_eq!(t.leaves(),1);assert_eq!(t.predict(&[999.]),2.);}
 #[test]fn minimum_leaf(){let x=(0..23).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..23).map(|i|i as f64).collect::<Vec<_>>();assert_eq!(Tree::fit(&x,&y,3,12).unwrap().leaves(),1);}
 #[test]fn rejects_nonfinite(){assert!(Tree::fit(&[vec![f64::NAN]],&[0.],1,1).is_err());}
}
