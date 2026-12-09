//! Fixed native-frequency distributed-lag aggregation on fold-standardized features.
use std::collections::BTreeMap;
pub struct Group{pub series:String,pub indices:[usize;4],pub frequency:String}
pub struct Aggregate{pub group:Group,pub mean:f64,pub scale:f64}
pub struct LagDesign{pub weights:[f64;4],pub aggregates:Vec<Aggregate>}
pub fn groups(names:&[String],flags:&BTreeMap<String,String>)->Vec<Group>{
 let index=names.iter().enumerate().map(|(i,n)|(n.as_str(),i)).collect::<BTreeMap<_,_>>();
 let mut out=vec![];
 for name in names{if let Some(series)=name.strip_suffix("__chg_lag0"){
  let keys=std::array::from_fn::<String,4,_>(|i|format!("{series}__chg_lag{i}"));
  if keys.iter().all(|k|index.contains_key(k.as_str())){
   let frequency=flags[name].clone();assert!(frequency=="M"||frequency=="Q");assert!(keys.iter().all(|k|flags[k]==frequency));
   let indices=std::array::from_fn(|i|index[keys[i].as_str()]);
   out.push(Group{series:series.into(),indices,frequency});
  }
 }}
 out.sort_by(|a,b|a.series.cmp(&b.series));out
}
fn value(row:&[f64],g:&Group,w:&[f64;4])->f64{(0..4).map(|j|row[g.indices[j]]*w[j]).sum()}
impl LagDesign{
 pub fn fit(z:&[Vec<f64>],gs:Vec<Group>,weights:[f64;4])->Result<Self,String>{
  if z.is_empty()||gs.is_empty()||!gs.iter().any(|g|g.frequency=="M")||!gs.iter().any(|g|g.frequency=="Q"){return Err("missing frequency group".into());}
  if weights.iter().any(|v|!v.is_finite()||*v<0.)||(weights.iter().sum::<f64>()-1.).abs()>1e-12{return Err("invalid lag weights".into());}
  let n=z.len() as f64;let mut aggregates=vec![];
  for g in gs{
   if z.iter().any(|row|g.indices.iter().any(|i|*i>=row.len()||!row[*i].is_finite())){return Err("invalid native lag input".into());}
   let mean=z.iter().map(|r|value(r,&g,&weights)).sum::<f64>()/n;
   let scale=(z.iter().map(|r|(value(r,&g,&weights)-mean).powi(2)).sum::<f64>()/n).sqrt();
   if !mean.is_finite()||!scale.is_finite()||scale<=1e-12{return Err(format!("constant aggregate {}",g.series));}
   aggregates.push(Aggregate{group:g,mean,scale});
  }Ok(Self{weights,aggregates})
 }
 pub fn project(&self,row:&[f64])->Vec<f64>{self.aggregates.iter().map(|a|(value(row,&a.group,&self.weights)-a.mean)/a.scale).collect()}
}
#[cfg(test)]mod tests{
 use super::*;
 fn fixture()->(Vec<String>,BTreeMap<String,String>){let mut names=vec![];let mut flags=BTreeMap::new();for (s,f) in [("A","M"),("B","Q"),("C","M")]{for j in 0..if s=="C"{3}else{4}{let k=format!("{s}__chg_lag{j}");names.push(k.clone());flags.insert(k,f.into());}}(names,flags)}
 #[test]fn complete_native_groups(){let(n,f)=fixture();let g=groups(&n,&f);assert_eq!(g.len(),2);assert_eq!(g[0].frequency,"M");assert_eq!(g[1].frequency,"Q");}
 #[test]fn frozen_weighted_projection(){let(n,f)=fixture();let z=vec![vec![-1.;n.len()],vec![1.;n.len()]];let d=LagDesign::fit(&z,groups(&n,&f),[8./15.,4./15.,2./15.,1./15.]).unwrap();assert_eq!(d.project(&z[1]),vec![1.,1.]);assert!(d.project(&vec![3.;n.len()]).iter().all(|v|(v-3.).abs()<1e-12));}
 #[test]fn reject_constant(){let(n,f)=fixture();assert!(LagDesign::fit(&[vec![1.;n.len()],vec![1.;n.len()]],groups(&n,&f),[0.25;4]).is_err());}
 #[test]fn reject_bad_weights(){let(n,f)=fixture();assert!(LagDesign::fit(&[vec![-1.;n.len()],vec![1.;n.len()]],groups(&n,&f),[0.5;4]).is_err());}
}
