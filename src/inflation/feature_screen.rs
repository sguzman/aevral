//! Training-only fixed feature ranking and pairwise product transforms.
use std::collections::BTreeSet;
#[derive(Debug)]pub struct Rank{pub index:usize,pub score:f64}
#[derive(Debug)]pub struct Product{pub left:usize,pub right:usize,pub name:String,pub status:&'static str,pub mean:f64,pub scale:f64}
pub struct Screen{pub ranking:Vec<Rank>,pub selected:Vec<usize>,pub products:Vec<Product>}
fn bits(v:f64)->u64{if v==0.{0}else{v.to_bits()}}
pub fn screen(z:&[Vec<f64>],y:&[f64],names:&[String],k:usize,m:usize)->Result<Screen,String>{
 let n=z.len();if n==0||y.len()!=n||k==0||k>names.len()||m>k||z.iter().any(|r|r.len()!=names.len()||r.iter().any(|v|!v.is_finite()))||y.iter().any(|v|!v.is_finite()){return Err("screen invalid shape".into());}
 let ym=y.iter().sum::<f64>()/n as f64;
 let mut ranking=(0..names.len()).map(|j|Rank{index:j,score:(z.iter().zip(y).map(|(r,v)|r[j]*(v-ym)).sum::<f64>()/n as f64).abs()}).collect::<Vec<_>>();
 if ranking.iter().any(|r|!r.score.is_finite()){return Err("nonfinite ranking".into());}
 ranking.sort_by(|a,b|b.score.total_cmp(&a.score).then_with(||names[a.index].cmp(&names[b.index])));
 let selected=ranking[..k].iter().map(|r|r.index).collect::<Vec<_>>();
 let mut top=selected[..m].to_vec();top.sort_by(|a,b|names[*a].cmp(&names[*b]));
 let mut seen=selected.iter().map(|j|z.iter().map(|r|bits(r[*j])).collect::<Vec<_>>()).collect::<BTreeSet<_>>();
 let mut products=vec![];
 for i in 0..top.len(){for j in i+1..top.len(){
  let(l,r)=(top[i],top[j]);let v=z.iter().map(|row|row[l]*row[r]).collect::<Vec<_>>();
  let mean=v.iter().sum::<f64>()/n as f64;let scale=(v.iter().map(|x|(x-mean).powi(2)).sum::<f64>()/n as f64).sqrt();
  if !mean.is_finite()||!scale.is_finite(){return Err("nonfinite product".into());}
  let status=if scale<=1e-12{"constant"}else if !seen.insert(v.iter().map(|x|bits((x-mean)/scale)).collect()){"duplicate"}else{"kept"};
  products.push(Product{left:l,right:r,name:format!("{}*{}",names[l],names[r]),status,mean,scale});
 }}
 Ok(Screen{ranking,selected,products})
}
impl Screen{
 pub fn transform(&self,row:&[f64],interactions:bool)->Vec<f64>{
  let mut v=self.selected.iter().map(|j|row[*j]).collect::<Vec<_>>();
  if interactions{v.extend(self.products.iter().filter(|p|p.status=="kept").map(|p|(row[p.left]*row[p.right]-p.mean)/p.scale));}v
 }
 pub fn names(&self,names:&[String],interactions:bool)->Vec<String>{
  let mut v=self.selected.iter().map(|j|names[*j].clone()).collect::<Vec<_>>();if interactions{v.extend(self.products.iter().filter(|p|p.status=="kept").map(|p|p.name.clone()));}v
 }
}
#[cfg(test)]mod tests{use super::*;
 #[test]fn rank_tie_and_frozen_product(){let z=vec![vec![-1.,-1.],vec![-1.,1.],vec![1.,-1.],vec![1.,1.]];let y=[-2.,0.,0.,2.];let names=vec!["z".into(),"a".into()];let s=screen(&z,&y,&names,2,2).unwrap();assert_eq!(s.selected,vec![1,0]);assert_eq!(s.products[0].name,"a*z");assert_eq!(s.transform(&[2.,3.],true),vec![3.,2.,6.]);}
 #[test]fn constant_product(){let z=vec![vec![-1.,-1.],vec![1.,1.]];let s=screen(&z,&[-1.,1.],&["a".into(),"b".into()],2,2).unwrap();assert_eq!(s.products[0].status,"constant");assert_eq!(s.transform(&[2.,3.],true).len(),2);}
 #[test]fn insufficient_features(){assert!(screen(&[vec![1.]],&[1.],&["a".into()],2,2).is_err());}
}
