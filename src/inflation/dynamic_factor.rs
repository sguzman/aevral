//! Two-step dynamic factors; diagonal transition and scalar observed-only Kalman updates.
#[path="pca.rs"] mod pca;
pub const K:usize=3;
pub type V=[f64;K];
pub type M=[[f64;K];K];
fn dot(a:&V,b:&V)->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
pub struct Params{pub a:V,pub q:V,pub h:Vec<V>,pub r:Vec<f64>,pub pairs:usize}
pub struct State{pub mean:V,pub cov:M}
fn spd(p:&M)->bool{
 let mut l=[[0.;K];K];for i in 0..K{for j in 0..=i{let v=p[i][j]-(0..j).map(|k|l[i][k]*l[j][k]).sum::<f64>();if i==j{if !(v>0.&&v.is_finite()){return false;}l[i][j]=v.sqrt();}else{l[i][j]=v/l[j][j];}}}true
}
impl Params{
 pub fn estimate(z:&[Vec<Option<f64>>],months:&[i32])->Result<Self,String>{
  let n=z.len();if n!=months.len()||n<25||months.windows(2).any(|w|w[1]<=w[0]){return Err("training calendar".into());}
  let p=z[0].len();if p<K||z.iter().any(|r|r.len()!=p||r.iter().flatten().any(|v|!v.is_finite())){return Err("training shape".into());}
  let dense=z.iter().map(|r|r.iter().map(|v|v.unwrap_or(0.)).collect::<Vec<_>>()).collect::<Vec<_>>();
  let pc=pca::fit(&dense,K)?;
  let fs=dense.iter().map(|r|{let v=pc.project(r,K);[v[0],v[1],v[2]]}).collect::<Vec<_>>();
  let pairs=(1..n).filter(|i|months[*i]==months[*i-1]+1).collect::<Vec<_>>();
  if pairs.len()<24{return Err("too few consecutive pairs".into());}
  let mut a=[0.;K];let mut q=[0.;K];
  for j in 0..K{
   let den=pairs.iter().map(|i|fs[*i-1][j].powi(2)).sum::<f64>();
   if !(den>1e-12&&den.is_finite()){return Err("zero transition denominator".into());}
   a[j]=(pairs.iter().map(|i|fs[*i-1][j]*fs[*i][j]).sum::<f64>()/den).clamp(-0.98,0.98);
   q[j]=(pairs.iter().map(|i|(fs[*i][j]-a[j]*fs[*i-1][j]).powi(2)).sum::<f64>()/pairs.len() as f64).max(0.01);
  }
  let h=(0..p).map(|i|std::array::from_fn(|j|pc.loadings[j][i]*pc.eigenvalues[j].sqrt())).collect::<Vec<V>>();
  let mut r=vec![];for i in 0..p{let(mut ss,mut count)=(0.,0);for (row,f) in z.iter().zip(&fs){if let Some(v)=row[i]{ss+=(v-dot(&h[i],f)).powi(2);count+=1;}}
   if count==0{return Err("empty observation variance".into());}r.push((ss/count as f64).max(0.1));}
  if a.iter().chain(&q).chain(&r).any(|v|!v.is_finite()){return Err("nonfinite parameters".into());}
  Ok(Self{a,q,h,r,pairs:pairs.len()})
 }
 pub fn initial(&self,scale:f64)->Result<State,String>{
  if !scale.is_finite()||scale<=0.{return Err("invalid Q scale".into());}
  let mut cov=[[0.;K];K];for i in 0..K{cov[i][i]=self.q[i]*scale/(1.-self.a[i]*self.a[i]);}
  if !spd(&cov){return Err("initial covariance".into());}Ok(State{mean:[0.;K],cov})
 }
 pub fn step(&self,s:&mut State,obs:&[Option<f64>],scale:f64)->Result<usize,String>{
  if obs.len()!=self.h.len()||self.r.len()!=self.h.len()||!scale.is_finite()||scale<=0.{return Err("invalid filter shape".into());}
  for i in 0..K{s.mean[i]*=self.a[i];for j in 0..K{s.cov[i][j]*=self.a[i]*self.a[j];}s.cov[i][i]+=self.q[i]*scale;}
  if !spd(&s.cov){return Err("predicted covariance not SPD".into());}
  let mut count=0;for (i,v) in obs.iter().enumerate(){let Some(x)=v else{continue;};if !x.is_finite(){return Err("nonfinite observation".into());}
   let h=&self.h[i];let ph:V=std::array::from_fn(|j|dot(&s.cov[j],h));let rv=self.r[i];let variance=dot(h,&ph)+rv;
   if !(variance>0.&&variance.is_finite()&&rv>0.){return Err("invalid innovation variance".into());}
   let gain:V=std::array::from_fn(|j|ph[j]/variance);let innovation=*x-dot(h,&s.mean);
   for j in 0..K{s.mean[j]+=gain[j]*innovation;}
   let im:M=std::array::from_fn(|j|std::array::from_fn(|k|if j==k{1.-gain[j]*h[k]}else{-gain[j]*h[k]}));
   let tmp:M=std::array::from_fn(|j|std::array::from_fn(|k|(0..K).map(|l|im[j][l]*s.cov[l][k]).sum()));
   let next:M=std::array::from_fn(|j|std::array::from_fn(|k|dot(&tmp[j],&im[k])+rv*gain[j]*gain[k]));
   s.cov=std::array::from_fn(|j|std::array::from_fn(|k|(next[j][k]+next[k][j])*0.5));
   if !spd(&s.cov)||s.mean.iter().any(|v|!v.is_finite()){return Err("posterior covariance or mean".into());}count+=1;
  }Ok(count)
 }
}
#[cfg(test)]mod tests{use super::*;
 fn params()->Params{Params{a:[0.5,0.2,0.],q:[0.75,0.96,1.],h:vec![[1.,0.,0.]],r:vec![1.],pairs:25}}
 #[test]fn scalar_posterior(){let p=params();let mut s=p.initial(1.).unwrap();assert_eq!(p.step(&mut s,&[Some(2.)],1.).unwrap(),1);assert!((s.mean[0]-1.).abs()<1e-12);assert!((s.cov[0][0]-0.5).abs()<1e-12);}
 #[test]fn missing_prediction_only(){let p=params();let mut s=p.initial(1.).unwrap();p.step(&mut s,&[Some(2.)],1.).unwrap();assert_eq!(p.step(&mut s,&[None],1.).unwrap(),0);assert!((s.mean[0]-0.5).abs()<1e-12);assert!((s.cov[0][0]-0.875).abs()<1e-12);}
 #[test]fn prefix_invariance(){let p=params();let mut s=p.initial(1.).unwrap();p.step(&mut s,&[Some(1.)],1.).unwrap();let first=s.mean;let mut t=p.initial(1.).unwrap();p.step(&mut t,&[Some(1.)],1.).unwrap();p.step(&mut t,&[Some(999.)],1.).unwrap();assert_eq!(first,s.mean);assert_ne!(first,t.mean);}
 #[test]fn reject_nonfinite(){let p=params();let mut s=p.initial(1.).unwrap();assert!(p.step(&mut s,&[Some(f64::NAN)],1.).is_err());}
 #[test]fn estimated_parameters(){let z=(0..48).map(|i|{let a=(i as f64*std::f64::consts::TAU/48.).sin();let b=(i as f64*std::f64::consts::TAU/48.).cos();let c=(2.*i as f64*std::f64::consts::TAU/48.).sin();vec![Some(a),Some(b),Some(c)]}).collect::<Vec<_>>();let p=Params::estimate(&z,&(0..48).collect::<Vec<_>>()).unwrap();assert_eq!(p.pairs,47);assert!(p.q.iter().all(|v|*v>=0.01));assert!(p.r.iter().all(|v|*v>=0.1));}
}
