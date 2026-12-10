//! Joint pinball-loss quantile stumps and sparse stagewise additive models.
pub const Q:[f64;3]=[0.1,0.5,0.9];
#[derive(Clone,Debug)]pub struct Leaf{pub n:usize,pub quantiles:[f64;3],pub loss:f64}
pub fn leaf(y:&[f64])->Leaf{
 let n=y.len();assert!(n>0);let mut a=y.to_vec();a.sort_by(f64::total_cmp);
 let quantiles=std::array::from_fn(|i|a[((n*[1,5,9][i]+9)/10)-1]);
 let loss=y.iter().map(|v|Q.iter().zip(&quantiles).map(|(q,p)|{let e=v-p;if e>=0.{q*e}else{(1.-q)*(-e)}}).sum::<f64>()).sum();
 Leaf{n,quantiles,loss}
}
pub struct QSplit{pub feature:usize,pub threshold:f64,pub gain:f64,pub left:Leaf,pub right:Leaf}
pub struct QuantileTree{pub root:Leaf,pub split:Option<QSplit>}
fn valid(x:&[Vec<f64>],y:&[f64])->bool{!x.is_empty()&&x.len()==y.len()&&!x[0].is_empty()&&x.iter().all(|r|r.len()==x[0].len()&&r.iter().all(|v|v.is_finite()))&&y.iter().all(|v|v.is_finite())}
impl QuantileTree{
 pub fn fit(x:&[Vec<f64>],y:&[f64])->Result<Self,String>{
  if !valid(x,y){return Err("invalid quantile input".into());}let n=y.len();let root=leaf(y);let mut split:Option<QSplit>=None;
  if n>=40{for j in 0..x[0].len(){let mut order=(0..n).collect::<Vec<_>>();order.sort_by(|a,b|x[*a][j].total_cmp(&x[*b][j]).then(a.cmp(b)));
   let ys=order.iter().map(|i|y[*i]).collect::<Vec<_>>();
   for k in 20..=n-20{if x[order[k-1]][j]>=x[order[k]][j]{continue;}let left=leaf(&ys[..k]);let right=leaf(&ys[k..]);let gain=root.loss-left.loss-right.loss;
    if gain>1e-12*root.loss.max(1.)&&split.as_ref().map_or(true,|v|gain>v.gain){split=Some(QSplit{feature:j,threshold:x[order[k-1]][j],gain,left,right});}
   }
  }}
  Ok(Self{root,split})
 }
 pub fn predict(&self,row:&[f64])->[f64;3]{match &self.split{None=>self.root.quantiles,Some(s)=>if row[s.feature]<=s.threshold{s.left.quantiles}else{s.right.quantiles}}}
}
pub const KINDS:[&str;4]=["linear","hinge_m1","hinge_0","hinge_1"];
fn raw(v:f64,kind:usize)->f64{match kind{0=>v,1=>(v+1.).max(0.),2=>v.max(0.),3=>(v-1.).max(0.),_=>unreachable!()}}
#[derive(Clone,Debug)]pub struct Basis{pub feature:usize,pub kind:usize,pub mean:f64,pub scale:f64}
impl Basis{fn value(&self,row:&[f64])->f64{(raw(row[self.feature],self.kind)-self.mean)/self.scale}}
pub struct Stage{pub basis:usize,pub increment:f64,pub gain:f64,pub training_sse:f64}
pub struct Additive{pub intercept:f64,pub basis:Vec<Basis>,pub stages:Vec<Stage>,pub root_sse:f64,pub training_sse:f64}
impl Additive{
 pub fn fit(x:&[Vec<f64>],y:&[f64],steps:usize)->Result<Self,String>{
  if !valid(x,y)||steps==0{return Err("invalid additive input".into());}let n=y.len() as f64;let mut basis=vec![];let mut columns=vec![];let mut norms=vec![];
  for j in 0..x[0].len(){for kind in 0..4{let mut col=x.iter().map(|r|raw(r[j],kind)).collect::<Vec<_>>();let mean=col.iter().sum::<f64>()/n;let scale=(col.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n).sqrt();
   if !mean.is_finite()||!scale.is_finite(){return Err("nonfinite basis".into());}if scale<=1e-12{continue;}
   for v in &mut col{*v=(*v-mean)/scale;}let norm=col.iter().map(|v|v*v).sum::<f64>();if !norm.is_finite()||norm<=0.{return Err("invalid norm".into());}
   basis.push(Basis{feature:j,kind,mean,scale});columns.push(col);norms.push(norm);
  }}
  let intercept=y.iter().sum::<f64>()/n;let mut residual=y.iter().map(|v|v-intercept).collect::<Vec<_>>();let root_sse=residual.iter().map(|v|v*v).sum::<f64>();let mut training_sse=root_sse;let mut stages=vec![];
  for _ in 0..steps{let mut best:Option<(usize,f64,f64)>=None;
   for (j,col) in columns.iter().enumerate(){let dot=residual.iter().zip(col).map(|(r,v)|r*v).sum::<f64>();let gain=dot*dot/norms[j];if !gain.is_finite(){return Err("nonfinite gain".into());}
    if gain>1e-12*training_sse.max(1.)&&best.as_ref().map_or(true,|v|gain>v.2){best=Some((j,0.5*dot/norms[j],gain));}
   }
   let Some((j,increment,gain))=best else{break;};for (r,v) in residual.iter_mut().zip(&columns[j]){*r-=increment*v;}
   let loss=residual.iter().map(|v|v*v).sum::<f64>();if !loss.is_finite()||loss>training_sse+1e-10*training_sse.max(1.){return Err("additive SSE increased".into());}
   training_sse=loss;stages.push(Stage{basis:j,increment,gain,training_sse});
  }
  Ok(Self{intercept,basis,stages,root_sse,training_sse})
 }
 pub fn predict(&self,row:&[f64])->f64{self.stages.iter().fold(self.intercept,|v,s|v+s.increment*self.basis[s.basis].value(row))}
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn order_statistics(){let l=leaf(&[0.,1.,2.,3.,4.,5.,6.,7.,8.,9.]);assert_eq!(l.quantiles,[0.,4.,8.]);}
 #[test]fn quantile_separation(){let x=(0..40).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..40).map(|i|if i<20{0.}else{2.}).collect::<Vec<_>>();let m=QuantileTree::fit(&x,&y).unwrap();assert_eq!(m.split.as_ref().unwrap().threshold,19.);assert_eq!(m.predict(&[20.]),[2.;3]);}
 #[test]fn no_crossing(){let m=QuantileTree::fit(&vec![vec![0.];24],&(0..24).map(|i|i as f64).collect::<Vec<_>>()).unwrap();let q=m.predict(&[0.]);assert!(q[0]<=q[1]&&q[1]<=q[2]);assert!(m.split.is_none());}
 #[test]fn additive_linear_fixture(){let x=(0..40).map(|i|vec![(i as f64-19.5)/10.]).collect::<Vec<_>>();let y=x.iter().map(|v|2.*v[0]).collect::<Vec<_>>();let m=Additive::fit(&x,&y,1).unwrap();assert_eq!(m.stages.len(),1);assert!((m.training_sse-m.root_sse*0.25).abs()<1e-10);assert!((m.predict(&[1.])-1.).abs()<1e-10);}
 #[test]fn constant_target(){let m=Additive::fit(&vec![vec![1.];24],&vec![2.;24],16).unwrap();assert_eq!(m.stages.len(),0);assert_eq!(m.predict(&[10.]),2.);}
}
