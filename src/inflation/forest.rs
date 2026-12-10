//! Seeded bootstrap forests and observed-cut extremely randomized trees.
#[derive(Clone,Debug)]pub struct Rng(pub u64);
impl Rng{
 pub fn next(&mut self)->u64{self.0=self.0.wrapping_add(0x9e3779b97f4a7c15);let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
 fn index(&mut self,n:usize)->usize{assert!(n>0);(self.next()%n as u64) as usize}
}
#[derive(Clone,Debug)]pub struct Split{pub feature:usize,pub threshold:f64,pub gain:f64,pub left:usize,pub right:usize}
#[derive(Clone,Debug)]pub struct Node{pub parent:Option<usize>,pub depth:usize,pub n:usize,pub mean:f64,pub sse:f64,pub split:Option<Split>}
#[derive(Clone,Debug)]pub struct Candidate{pub node:usize,pub feature:usize,pub threshold:Option<f64>}
#[derive(Clone,Debug)]pub struct Tree{pub seed:u64,pub draws:Vec<usize>,pub nodes:Vec<Node>,pub candidates:Vec<Candidate>}
pub struct Forest{pub trees:Vec<Tree>,pub mtry:usize}
impl Tree{
 fn grow(&mut self,x:&[Vec<f64>],y:&[f64],ids:&[usize],parent:Option<usize>,depth:usize,mtry:usize,extra:bool,rng:&mut Rng)->usize{
  let n=ids.len();let mean=ids.iter().map(|i|y[*i]).sum::<f64>()/n as f64;let sse=ids.iter().map(|i|(y[*i]-mean).powi(2)).sum::<f64>();
  let id=self.nodes.len();self.nodes.push(Node{parent,depth,n,mean,sse,split:None});
  if depth==3||n<24{return id;}
  let p=x[0].len();let mut pool=(0..p).collect::<Vec<_>>();for i in 0..mtry{let j=i+rng.index(p-i);pool.swap(i,j);}pool.truncate(mtry);pool.sort_unstable();
  let mut best:Option<(usize,f64,f64)>=None;
  for j in pool{
   let mut order=ids.to_vec();order.sort_by(|a,b|x[*a][j].total_cmp(&x[*b][j]).then(a.cmp(b)));
   let valid=(12..=n-12).filter(|k|x[order[*k-1]][j]<x[order[*k]][j]).collect::<Vec<_>>();
   let picked=if extra&&!valid.is_empty(){Some(valid[rng.index(valid.len())])}else{None};
   self.candidates.push(Candidate{node:id,feature:j,threshold:picked.map(|k|x[order[k-1]][j])});
   let total=order.iter().map(|i|y[*i]-mean).sum::<f64>();let total_sq=order.iter().map(|i|(y[*i]-mean).powi(2)).sum::<f64>();
   let(mut sum,mut sq)=(0.,0.);
   for k in 1..n{let v=y[order[k-1]]-mean;sum+=v;sq+=v*v;if k<12||n-k<12||x[order[k-1]][j]>=x[order[k]][j]||(extra&&picked!=Some(k)){continue;}
    let l=(sq-sum*sum/k as f64).max(0.);let r=((total_sq-sq)-(total-sum).powi(2)/(n-k) as f64).max(0.);let gain=sse-l-r;
    if gain>1e-12*sse.max(1.)&&best.as_ref().map_or(true,|b|gain>b.2){best=Some((j,x[order[k-1]][j],gain));}
   }
  }
  if let Some((feature,threshold,gain))=best{let(l,r):(Vec<_>,Vec<_>)=ids.iter().copied().partition(|i|x[*i][feature]<=threshold);assert!(l.len()>=12&&r.len()>=12);
   let left=self.grow(x,y,&l,Some(id),depth+1,mtry,extra,rng);let right=self.grow(x,y,&r,Some(id),depth+1,mtry,extra,rng);
   self.nodes[id].split=Some(Split{feature,threshold,gain,left,right});}
  id
 }
 pub fn predict(&self,row:&[f64])->f64{let mut i=0;loop{let n=&self.nodes[i];if let Some(s)=&n.split{i=if row[s.feature]<=s.threshold{s.left}else{s.right};}else{return n.mean;}}}
}
impl Forest{
 pub fn fit(x:&[Vec<f64>],y:&[f64],extra:bool,seed:u64)->Result<Self,String>{
  if x.is_empty()||x.len()!=y.len(){return Err("invalid forest rows".into());}let p=x[0].len();
  if p==0||x.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite()))||y.iter().any(|v|!v.is_finite()){return Err("invalid forest input".into());}
  let mtry=(p as f64).sqrt().floor().max(1.) as usize;let mut master=Rng(seed);let mut trees=vec![];
  for _ in 0..32{let seed=master.next();let mut rng=Rng(seed);let draws=if extra{(0..x.len()).collect::<Vec<_>>()}else{(0..x.len()).map(|_|rng.index(x.len())).collect()};
   let mut t=Tree{seed,draws:draws.clone(),nodes:vec![],candidates:vec![]};t.grow(x,y,&draws,None,0,mtry,extra,&mut rng);trees.push(t);}
  Ok(Self{trees,mtry})
 }
 pub fn predict(&self,row:&[f64])->f64{self.trees.iter().map(|t|t.predict(row)).sum::<f64>()/self.trees.len() as f64}
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn splitmix_fixture(){let mut r=Rng(0);assert_eq!(r.next(),0xe220a8397b1dcdaf);assert_eq!(r.next(),0x6e789e6aa1b965f4);}
 #[test]fn deterministic_draws(){let x=(0..60).map(|i|vec![i as f64,(i%5) as f64]).collect::<Vec<_>>();let y=(0..60).map(|i|i as f64/10.).collect::<Vec<_>>();let a=Forest::fit(&x,&y,false,42).unwrap();let b=Forest::fit(&x,&y,false,42).unwrap();assert_eq!(a.trees.len(),32);assert_eq!(a.trees[0].draws,b.trees[0].draws);assert_eq!(a.predict(&x[10]),b.predict(&x[10]));assert_ne!(a.trees[0].draws,(0..60).collect::<Vec<_>>());}
 #[test]fn extra_no_bootstrap(){let x=(0..60).map(|i|vec![i as f64]).collect::<Vec<_>>();let y=(0..60).map(|i|i as f64).collect::<Vec<_>>();let a=Forest::fit(&x,&y,true,137).unwrap();for t in a.trees{assert_eq!(t.draws,(0..60).collect::<Vec<_>>());for n in &t.nodes{assert!(n.n>=12);if let Some(s)=&n.split{assert!(t.candidates.iter().any(|c|c.feature==s.feature&&c.threshold==Some(s.threshold)));}}}}
 #[test]fn constant_leaf(){let a=Forest::fit(&vec![vec![1.];50],&vec![2.;50],true,42).unwrap();assert!(a.trees.iter().all(|t|t.nodes.len()==1));assert_eq!(a.predict(&[100.]),2.);}
 #[test]fn reject_invalid(){assert!(Forest::fit(&[vec![f64::NAN]],&[1.],false,42).is_err());}
}
