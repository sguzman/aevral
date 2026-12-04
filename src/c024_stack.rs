//! P07 deterministic convex stacking numerical core.
pub const N:usize=10;
pub type Weights=[f64;N];
pub const U:Weights=[0.1;N];
const LAMBDA:f64=0.01;
const SHRINK:f64=0.1;
const TOL:f64=1e-8;
const STEPS:usize=200000;
#[derive(Clone,Debug)]pub struct Stats{pub mass:f64,pub n:usize,pub gram:[[f64;N];N],pub cross:Weights}
impl Default for Stats{fn default()->Self{Self{mass:0.,n:0,gram:[[0.;N];N],cross:[0.;N]}}}
impl Stats{
 pub fn add(&mut self,p:Weights,y:f64,mass:f64)->Result<(),String>{
  if !mass.is_finite()||mass<=0.||!y.is_finite()||p.iter().any(|x|!x.is_finite()){return Err("invalid stack row".into())}
  // Subtract target before accumulating: on the simplex sum(w)=1,
  // MSE equals w' E[(p-y)(p-y)'] w. This reduces conditioning problems.
  let e=p.map(|x|x-y);self.mass+=mass;self.n+=1;
  for i in 0..N{for j in 0..N{self.gram[i][j]+=mass*e[i]*e[j];}}
  Ok(())
 }
 pub fn merge(&mut self,other:&Self)->Result<(),String>{
  self.mass+=other.mass;self.n+=other.n;
  for i in 0..N{for j in 0..N{self.gram[i][j]+=other.gram[i][j];}}
  if !self.mass.is_finite()||self.gram.iter().flatten().any(|x|!x.is_finite()){return Err("nonfinite moments".into())}Ok(())
 }
 fn normalized(&self)->Result<[[f64;N];N],String>{
  if self.mass<=0.||!self.mass.is_finite(){return Err("empty or invalid moments".into())}
  let g=self.gram.map(|r|r.map(|x|x/self.mass));if g.iter().flatten().any(|v|!v.is_finite()){return Err("invalid moments".into())}Ok(g)
 }
}
pub fn project(x:Weights)->Result<Weights,String>{
 if x.iter().any(|v|!v.is_finite()){return Err("nonfinite simplex input".into())}
 let mut s=x;s.sort_by(|a,b|b.total_cmp(a));let mut sum=0.;let mut theta=0.;
 for(i,v)in s.into_iter().enumerate(){sum+=v;let t=(sum-1.)/(i+1)as f64;if v>t{theta=t;}}
 let z=x.map(|v|(v-theta).max(0.));if (z.iter().sum::<f64>()-1.).abs()>1e-10{return Err("simplex projection failed".into())}Ok(z)
}
fn dot(a:&Weights,b:&Weights)->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn trace(g:&[[f64;N];N])->f64{(0..N).map(|i|g[i][i]).sum()}
fn grad(g:&[[f64;N];N],w:&Weights)->Weights{std::array::from_fn(|i|2.*dot(&g[i],w)+2.*LAMBDA*(w[i]-U[i]))}
fn step(w:Weights,g:Weights,eta:f64)->Result<(Weights,f64),String>{
 let z=project(std::array::from_fn(|i|w[i]-eta*g[i]))?;
 let err=(0..N).map(|i|(z[i]-w[i]).abs()/eta).fold(0.,f64::max);Ok((z,err))
}
#[derive(Debug,Clone)]pub struct Solution{pub weights:Weights,pub steps:usize,pub mapping:f64}
pub fn fit(s:&Stats)->Result<Solution,String>{
 if s.n==0&&s.mass==0.{return Ok(Solution{weights:U,steps:0,mapping:0.})}
 let g=s.normalized()?;let eta=1./(2.*trace(&g)+2.*LAMBDA*N as f64);
 if !eta.is_finite()||eta<=0.{return Err("invalid trace".into())}
 let mut w=U;
 for k in 1..=STEPS{let(z,mapping)=step(w,grad(&g,&w),eta)?;if mapping<=TOL{return Ok(Solution{weights:w,steps:k,mapping})}w=z;}
 Err("convex stack did not converge".into())
}
#[derive(Debug,Clone)]pub struct Shared{pub common:Weights,pub sites:Vec<Weights>,pub steps:usize,pub mapping:f64}
pub fn fit_shared(s:&[Stats])->Result<Shared,String>{
 if s.len()!=8{return Err("eight sites required".into())}
 let gs=s.iter().map(Stats::normalized).collect::<Result<Vec<_>,_>>()?;let k=gs.len()as f64;
 // Hessian trace of the joint objective, including common/site coupling.
 let eta=1./(2.*gs.iter().map(trace).sum::<f64>()/k+4.*SHRINK*N as f64+4.*LAMBDA*N as f64);
 if !eta.is_finite()||eta<=0.{return Err("invalid joint trace".into())}
 let mut w=U;let mut v=vec![U;gs.len()];
 for it in 1..=STEPS{
  let dw=std::array::from_fn(|i|2.*SHRINK*(w[i]-v.iter().map(|a|a[i]).sum::<f64>()/k)+2.*LAMBDA*(w[i]-U[i]));
  let(wn,mut mapping)=step(w,dw,eta)?;let mut vn=Vec::with_capacity(v.len());
  for(g,a)in gs.iter().zip(&v){let d=std::array::from_fn(|i|(2.*dot(&g[i],a)+2.*SHRINK*(a[i]-w[i])+2.*LAMBDA*(a[i]-U[i]))/k);let(z,m)=step(*a,d,eta)?;vn.push(z);mapping=mapping.max(m);}
  if mapping<=TOL{return Ok(Shared{common:w,sites:v,steps:it,mapping})}w=wn;v=vn;
 }Err("city-shared stack did not converge".into())
}
pub fn predict(w:&Weights,p:&Weights)->Result<f64,String>{
 if w.iter().any(|x|!x.is_finite()||*x<0.)||(w.iter().sum::<f64>()-1.).abs()>1e-10||p.iter().any(|x|!x.is_finite()){return Err("invalid stack inference".into())}
 let y=dot(w,p);if !y.is_finite(){return Err("nonfinite forecast".into())}Ok(y)
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn simplex(){let mut x=[-1.;N];x[0]=2.;x[1]=2.;let z=project(x).unwrap();assert_eq!(z[0],0.5);assert_eq!(z[1],0.5);assert_eq!(z[2],0.);}
 #[test]fn equal_and_empty(){assert_eq!(fit(&Stats::default()).unwrap().weights,U);let mut s=Stats::default();s.add([5.;N],4.,1.).unwrap();let a=fit(&s).unwrap();assert!(a.weights.iter().all(|x|(x-0.1).abs()<1e-12));}
 #[test]fn known_quadratic(){let mut s=Stats::default();let mut p=[0.;N];p[0]=1.;s.add(p,0.,1.).unwrap();let a=fit(&s).unwrap();let exact=LAMBDA/(N as f64*LAMBDA+(N-1)as f64);assert!((a.weights[0]-exact).abs()<1e-6);assert!(a.mapping<=TOL);assert!(predict(&a.weights,&p).is_ok());}
 #[test]fn identical_sites(){let mut s=Stats::default();s.add([2.;N],2.,1.).unwrap();let a=fit_shared(&vec![s;8]).unwrap();assert_eq!(a.sites.len(),8);assert!(a.common.iter().all(|x|(x-0.1).abs()<1e-12));assert!(a.mapping<=TOL);}
}
