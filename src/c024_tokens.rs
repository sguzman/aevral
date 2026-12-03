//! Frozen P02 token layouts and trainable shared embeddings.
use crate::{c024_features::Track,c024_transformer::{Token,D}};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{ItA,ItB,PtB,PtC}
impl Recipe{
 pub fn track(self)->Track{match self{Self::ItA=>Track::A,Self::ItB|Self::PtB=>Track::B,Self::PtC=>Track::C}}
 pub fn patches(self)->usize{match self{Self::PtB=>6,Self::PtC=>14,_=>0}}
 pub fn embedding_dims(self)->Vec<usize>{match self{Self::ItA=>vec![72,1,1,1,1,4],Self::ItB=>vec![144,4],_=>vec![24]}}
 pub fn readout_width(self)->usize{if self.patches()==0{D}else{5*self.patches()*D+4}}
}
#[derive(Clone,Debug)]
pub struct Item{pub block:usize,pub position:Option<usize>,pub values:Vec<f64>}
pub fn layout(recipe:Recipe,x:&[f64])->Result<Vec<Vec<Item>>,String>{
 if x.len()!=recipe.track().width()||x.iter().any(|v|!v.is_finite()){return Err("invalid token input".into())}
 let item=|block,position,values|Item{block,position,values};
 match recipe{
 Recipe::ItA=>{
 let mut t=vec![item(0,None,x[..72].to_vec())];
 for j in 0..4{t.push(item(j+1,None,vec![x[76+j]]));}
 t.push(item(5,None,x[72..76].to_vec()));Ok(vec![t])
 },
 Recipe::ItB=>{
 let mut t=Vec::new();
 for j in 0..5{let v=(0..72).map(|h|x[h*10+j]).chain((0..72).map(|h|x[h*10+5+j])).collect();t.push(item(0,None,v));}
 t.push(item(1,None,x[720..].to_vec()));Ok(vec![t])
 },
 _=>{
 let n=recipe.patches();
 Ok((0..5).map(|j|(0..n).map(|p|{
 let v=(0..12).map(|h|x[(p*12+h)*10+j]).chain((0..12).map(|h|x[(p*12+h)*10+5+j])).collect();
 item(0,Some(p),v)
 }).collect()).collect())
 }
 }
}
#[derive(Clone,Debug)]
pub struct Embedding{recipe:Recipe,pub weights:Vec<f64>}
impl Embedding{
 pub fn count(recipe:Recipe)->usize{recipe.embedding_dims().iter().map(|n|(n+1)*D).sum::<usize>()+recipe.patches()*D}
 fn offset(&self,b:usize)->usize{self.recipe.embedding_dims()[..b].iter().map(|n|(n+1)*D).sum()}
 fn position_offset(&self)->usize{Self::count(self.recipe)-self.recipe.patches()*D}
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let mut state=seed.max(1);let mut w=Vec::new();
 let mut sample=|s:f64|{state^=state<<13;state^=state>>7;state^=state<<17;(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*s};
 for n in recipe.embedding_dims(){let s=(6./(n+D)as f64).sqrt();w.extend((0..n*D).map(|_|sample(s)));w.extend([0.;D]);}
 let p=recipe.patches();if p>0{let s=(6./(p+D)as f64).sqrt();w.extend((0..p*D).map(|_|sample(s)));}
 Self{recipe,weights:w}
 }
 fn check(&self,item:&Item)->Result<usize,String>{
 let dims=self.recipe.embedding_dims();let n=*dims.get(item.block).ok_or("invalid embedding block")?;
 if item.values.len()!=n||self.weights.len()!=Self::count(self.recipe)||item.values.iter().chain(&self.weights).any(|x|!x.is_finite())||match item.position{Some(p)=>p>=self.recipe.patches(),None=>self.recipe.patches()!=0}{return Err("invalid embedding".into())}Ok(n)
 }
 pub fn forward(&self,item:&Item)->Result<Token,String>{
 let n=self.check(item)?;let o=self.offset(item.block);
 Ok(std::array::from_fn(|j|self.weights[o+n*D+j]+(0..n).map(|i|self.weights[o+j*n+i]*item.values[i]).sum::<f64>()+item.position.map(|p|self.weights[self.position_offset()+p*D+j]).unwrap_or(0.)))
 }
 pub fn backward(&self,item:&Item,dy:Token,g:&mut[f64])->Result<(),String>{
 let n=self.check(item)?;if g.len()!=self.weights.len()||dy.iter().any(|v|!v.is_finite()){return Err("invalid embedding gradient".into())}
 let o=self.offset(item.block);
 for j in 0..D{for i in 0..n{g[o+j*n+i]+=dy[j]*item.values[i];}g[o+n*D+j]+=dy[j];if let Some(p)=item.position{g[self.position_offset()+p*D+j]+=dy[j];}}
 Ok(())
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn layout_reference(){
 let a:Vec<_>=(0..80).map(|i|i as f64).collect();let t=layout(Recipe::ItA,&a).unwrap();
 assert_eq!(t[0][0].values,a[..72]);assert_eq!(t[0][1].values,[76.]);assert_eq!(t[0][5].values,[72.,73.,74.,75.]);
 for r in [Recipe::ItB,Recipe::PtB,Recipe::PtC]{let x:Vec<_>=(0..r.track().width()).map(|i|i as f64).collect();let t=layout(r,&x).unwrap();
 if r==Recipe::ItB{assert_eq!(t[0].len(),6);assert_eq!(t[0][2].values[71],712.);assert_eq!(t[0][2].values[72],7.);assert_eq!(t[0][4].block,0);}
 else{assert_eq!(t.len(),5);assert_eq!(t[2].len(),r.patches());assert_eq!(t[2][1].values[0],122.);assert_eq!(t[2][1].values[12],127.);assert_eq!(t[2][1].position,Some(1));}}
 }
 #[test]fn shared_embedding_gradient(){
 for r in [Recipe::ItA,Recipe::ItB,Recipe::PtB,Recipe::PtC]{
 let x:Vec<_>=(0..r.track().width()).map(|i|(i%13)as f64/13.).collect();
 let t=layout(r,&x).unwrap();let m=Embedding::new(r,42);let mut g=vec![0.;m.weights.len()];
 let dy=std::array::from_fn(|i|i as f64/8.-0.2);
 for i in t.iter().flatten(){m.backward(i,dy,&mut g).unwrap();}
 let loss=|m:&Embedding|t.iter().flatten().map(|i|m.forward(i).unwrap().iter().zip(dy).map(|(a,b)|a*b).sum::<f64>()).sum::<f64>();
 for i in 0..g.len(){let mut p=m.clone();let mut q=m.clone();p.weights[i]+=1e-6;q.weights[i]-=1e-6;assert!(((loss(&p)-loss(&q))/2e-6-g[i]).abs()<2e-6);}
 }
 }
}
