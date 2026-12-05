//! P03 frozen paired temporal block bootstrap, no fitted forecasting model.
pub const REPLICATES:usize=4096;
pub const WIDTHS:[usize;3]=[7,14,28];
#[derive(Clone,Copy,Default,Debug)]
pub struct Block{pub n:u64,pub candidate_abs:f64,pub control_abs:f64}
impl Block{
 pub fn add(&mut self,target:f64,candidate:f64,control:f64)->Result<(),String>{
  if [target,candidate,control].iter().any(|v|!v.is_finite()){return Err("nonfinite paired row".into())}
  self.n+=1;self.candidate_abs+=(candidate-target).abs();self.control_abs+=(control-target).abs();Ok(())
 }
}
pub fn block_count(start:i64,end:i64,width:usize)->Result<usize,String>{
 if !WIDTHS.contains(&width)||start<0||end<=start||start%1440!=0||end%1440!=0{return Err("invalid block calendar".into())}
 Ok(((end-start)as usize).div_ceil(width*1440))
}
pub fn block_index(origin:i64,start:i64,end:i64,width:usize)->Result<usize,String>{
 let n=block_count(start,end,width)?;let first=origin.checked_add(60).ok_or("origin overflow")?;
 if first<start||first>=end||origin%60!=0{return Err("origin outside calendar".into())}
 let i=((first-start)as usize)/(width*1440);if i>=n{return Err("block index".into())}Ok(i)
}
struct Rng(u64);
impl Rng{
 fn next(&mut self)->u64{let mut x=self.0;x^=x<<13;x^=x>>7;x^=x<<17;self.0=x;x}
 fn index(&mut self,n:usize)->usize{
  // Xorshift64 has nonzero output support 1..=MAX. Shift to 0..MAX-1
  // and reject the incomplete tail to avoid modulo bias.
  let n=n as u64;let limit=u64::MAX-u64::MAX%n;loop{let x=self.next()-1;if x<limit{return (x%n)as usize}}
 }
}
fn validate(sites:&[Vec<Block>])->Result<usize,String>{
 let n=sites.first().ok_or("missing sites")?.len();
 if n==0||sites.iter().any(|s|s.len()!=n||s.iter().any(|b|!b.candidate_abs.is_finite()||!b.control_abs.is_finite()||b.candidate_abs<0.||b.control_abs<0.||(b.n==0&&(b.candidate_abs!=0.||b.control_abs!=0.)))){return Err("invalid paired blocks".into())}Ok(n)
}
fn ratio(sites:&[Vec<Block>],counts:&[usize])->Option<f64>{
 let mut sum=0.;for s in sites{
  let(mut a,mut b,mut n)=(0.,0.,0u64);
  for (x,&k)in s.iter().zip(counts){a+=x.candidate_abs*k as f64;b+=x.control_abs*k as f64;n=n.checked_add(x.n.checked_mul(k as u64)?)?;}
  if n==0||b<=0.||!a.is_finite()||!b.is_finite(){return None}sum+=a/b;
 }let v=sum/sites.len()as f64;if v.is_finite(){Some(v)}else{None}
}
fn quantile(v:&[f64],p:f64)->f64{let i=(v.len()-1)as f64*p;let lo=i.floor()as usize;let hi=i.ceil()as usize;v[lo]+(v[hi]-v[lo])*(i-lo as f64)}
#[derive(Debug)]
pub struct Interval{pub estimate:f64,pub lower:Option<f64>,pub upper:Option<f64>,pub valid:usize}
pub fn paired(sites:&[Vec<Block>])->Result<Interval,String>{
 let n=validate(sites)?;let estimate=ratio(sites,&vec![1;n]).ok_or("undefined full-cohort ratio")?;
 let mut rng=Rng(42);let mut v=Vec::with_capacity(REPLICATES);let mut counts=vec![0;n];
 for _ in 0..REPLICATES{counts.fill(0);for _ in 0..n{counts[rng.index(n)]+=1;}if let Some(x)=ratio(sites,&counts){v.push(x);}}
 v.sort_by(f64::total_cmp);
 let(lower,upper)=if v.is_empty(){(None,None)}else{(Some(quantile(&v,0.025)),Some(quantile(&v,0.975)))};
 Ok(Interval{estimate,lower,upper,valid:v.len()})
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn fixed_ratios_and_equal_sites(){
  let a=Block{n:2,candidate_abs:2.,control_abs:4.};let b=Block{n:200,candidate_abs:300.,control_abs:100.};
  let x=paired(&[vec![a;4],vec![b;4]]).unwrap();assert_eq!(x.valid,4096);assert_eq!(x.estimate,1.75);assert_eq!(x.lower,Some(1.75));assert_eq!(x.upper,Some(1.75));
 }
 #[test]fn invalid_replicates_and_determinism(){
  let a=Block{n:24,candidate_abs:1.,control_abs:2.};let s=vec![vec![a,Block::default()],vec![Block::default(),a]];
  let x=paired(&s).unwrap();let y=paired(&s).unwrap();assert!(x.valid>0&&x.valid<4096);assert_eq!(x.valid,y.valid);assert_eq!(x.lower,Some(0.5));assert_eq!(x.upper,y.upper);
 }
 #[test]fn calendar(){assert_eq!(block_count(1440,1440*366,7).unwrap(),53);assert_eq!(block_index(1440-60,1440,1440*366,7).unwrap(),0);assert_eq!(block_index(1440*8-60,1440,1440*366,7).unwrap(),1);assert!(block_index(1440*366-60,1440,1440*366,7).is_err());}
 #[test]fn interpolation(){assert_eq!(quantile(&[0.,10.,20.],0.25),5.);}
}
