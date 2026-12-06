//! End-to-end C024 transformer adaptations; shared encoder gradients accumulated
//! over independently encoded channels, then one clipped Adam update.
use crate::{adam::Adam,c024_tokens::{self,Embedding,Recipe},c024_transformer::{Encoder,Token,D,PARAMETERS}};
pub struct Network{pub recipe:Recipe,pub embedding:Embedding,pub encoder:Encoder,pub head:Vec<f64>}
impl Network{
 pub fn new(recipe:Recipe,seed:u64)->Self{
  let n=recipe.readout_width();let mut state=seed.max(1);let scale=(6./(n+24)as f64).sqrt();
  let mut head:Vec<_>=(0..n*24).map(|_|{state^=state<<13;state^=state>>7;state^=state<<17;(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*scale}).collect();head.extend([0.;24]);
  Self{recipe,embedding:Embedding::new(recipe,seed),encoder:Encoder::new(seed),head}
 }
 /// Exact inference weights, recipe-bound, little-endian, versioned.
 pub fn save(&self)->Result<Vec<u8>,String>{
  if self.embedding.weights.len()!=Embedding::count(self.recipe)||self.encoder.weights.len()!=PARAMETERS||self.head.len()!=24*(self.recipe.readout_width()+1){return Err("invalid network shape".into())}
  let mut b=b"AEVC024T\x01".to_vec();b.push(Self::tag(self.recipe));
  for &v in self.embedding.weights.iter().chain(&self.encoder.weights).chain(&self.head){
   if !v.is_finite(){return Err("nonfinite network weight".into())}b.extend(v.to_le_bytes());
  }Ok(b)
 }
 fn tag(r:Recipe)->u8{match r{Recipe::ItA=>0,Recipe::ItB=>1,Recipe::PtB=>2,Recipe::PtC=>3}}
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024T\x01").ok_or("bad network version")?;
  let mut m=Self::new(recipe,42);
  if b.first()!=Some(&Self::tag(recipe))||b.len()!=1+8*m.parameters(){return Err("network recipe or length mismatch".into())}
  for (w,c) in m.embedding.weights.iter_mut().chain(&mut m.encoder.weights).chain(&mut m.head).zip(b[1..].chunks_exact(8)){
   *w=f64::from_le_bytes(c.try_into().unwrap());if !w.is_finite(){return Err("nonfinite network weight".into())}
  }Ok(m)
 }
 pub fn parameters(&self)->usize{self.embedding.weights.len()+self.encoder.weights.len()+self.head.len()}
 fn encode(&self,x:&[f64])->Result<(Vec<Vec<c024_tokens::Item>>,Vec<Vec<Token>>,Vec<f64>),String>{
  let groups=c024_tokens::layout(self.recipe,x)?;
  let mut encoded=Vec::new();let mut flat=Vec::new();
  for group in &groups{
   let tokens=group.iter().map(|item|self.embedding.forward(item)).collect::<Result<Vec<_>,_>>()?;
   let out=self.encoder.forward(&tokens)?;
   if self.recipe.patches()==0{flat.extend(out[0]);}else{flat.extend(out.into_iter().flatten());}
   encoded.push(tokens);
  }
  if self.recipe.patches()>0{flat.extend(&x[x.len()-4..]);}
  if flat.len()!=self.recipe.readout_width(){return Err("readout width mismatch".into())}
  Ok((groups,encoded,flat))
 }
 fn readout(&self,flat:&[f64])->Result<[f64;24],String>{
  let n=self.recipe.readout_width();
  if flat.len()!=n||self.head.len()!=24*(n+1){return Err("head shape mismatch".into())}
  let p=std::array::from_fn(|j|self.head[24*n+j]+self.head[j*n..(j+1)*n].iter().zip(flat).map(|(a,b)|a*b).sum::<f64>());
  if p.iter().any(|v|!v.is_finite()){return Err("nonfinite forecast".into())}Ok(p)
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{self.readout(&self.encode(x)?.2)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
  let (groups,tokens,flat)=self.encode(x)?;let p=self.readout(&flat)?;
  let n=flat.len();let mut gh=vec![0.;self.head.len()];let mut df=vec![0.;n];let mut loss=0.;
  for j in 0..24{let e=p[j]-y[j];loss+=e*e/24.;let d=2.*e/24.;gh[24*n+j]=d;for i in 0..n{gh[j*n+i]=d*flat[i];df[i]+=self.head[j*n+i]*d;}}
  let mut ge=vec![0.;self.embedding.weights.len()];let mut gt=vec![0.;PARAMETERS];let mut pos=0;
  for (group,t) in groups.iter().zip(tokens){
   let mut dy=vec![[0.;D];t.len()];
   if self.recipe.patches()==0{dy[0].copy_from_slice(&df[..D]);}
   else{for d in &mut dy{d.copy_from_slice(&df[pos..pos+D]);pos+=D;}}
   let dx=self.encoder.backward(&t,&dy,&mut gt)?;
   for (item,d) in group.iter().zip(dx){self.embedding.backward(item,d,&mut ge)?;}
  }
  ge.extend(gt);ge.extend(gh);
  if !loss.is_finite()||ge.iter().any(|v|!v.is_finite()){return Err("nonfinite model gradient".into())}
  Ok((loss,ge))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
  let (loss,g)=self.gradient(x,y)?;
  let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));
  if !norm.is_finite(){return Err("nonfinite gradient norm".into())}
  let factor=if norm>5.{5./norm}else{1.};
  opt.begin();for (w,d) in self.embedding.weights.iter_mut().chain(&mut self.encoder.weights).chain(&mut self.head).zip(g){opt.update(w,d*factor);}opt.finish();
  Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn exact_network_reload(){
  for r in [Recipe::ItA,Recipe::ItB,Recipe::PtB,Recipe::PtC]{
   let mut m=Network::new(r,42);let x=vec![0.2;r.track().width()];let mut opt=Adam::new(m.parameters(),0.001);
   m.step(&x,&[0.3;24],&mut opt).unwrap();let b=m.save().unwrap();let z=Network::load(&b,r).unwrap();
   assert_eq!(m.forward(&x).unwrap(),z.forward(&x).unwrap());assert_eq!(b,z.save().unwrap());
   assert!(Network::load(&b[..b.len()-1],r).is_err());
   let other=if r==Recipe::ItA{Recipe::ItB}else{Recipe::ItA};assert!(Network::load(&b,other).is_err());
   let mut bad=b.clone();let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(Network::load(&bad,r).is_err());
  }
 }
 #[test]fn end_to_end_gradient_and_learning(){
  for recipe in [Recipe::ItA,Recipe::ItB,Recipe::PtB,Recipe::PtC]{
   let mut m=Network::new(recipe,42);
   let x:Vec<_>=(0..recipe.track().width()).map(|i|((i*13)%29)as f64/29.-0.5).collect();
   let y=std::array::from_fn(|i|i as f64/24.-0.5);
   let (initial,g)=m.gradient(&x,&y).unwrap();let e=m.embedding.weights.len();let t=e+PARAMETERS;
   let indices=[0,e/2,e-1,e,e+71,e+144,e+288,e+304,e+448,t-1,t,t+m.head.len()/2,m.parameters()-1];
   for i in indices{
    let w=if i<e{&mut m.embedding.weights[i]}else if i<t{&mut m.encoder.weights[i-e]}else{&mut m.head[i-t]};let old=*w;*w=old+1e-6;
    let p=m.gradient(&x,&y).unwrap().0;
    let w=if i<e{&mut m.embedding.weights[i]}else if i<t{&mut m.encoder.weights[i-e]}else{&mut m.head[i-t]};*w=old-1e-6;
    let q=m.gradient(&x,&y).unwrap().0;
    let w=if i<e{&mut m.embedding.weights[i]}else if i<t{&mut m.encoder.weights[i-e]}else{&mut m.head[i-t]};*w=old;
    assert!(((p-q)/2e-6-g[i]).abs()<3e-6,"{recipe:?} parameter {i}");
   }
   let mut opt=Adam::new(m.parameters(),0.001);
   for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}
   assert!(m.gradient(&x,&y).unwrap().0<initial*0.05,"{recipe:?}");
  }
 }
}

/// Station-fold adapter; same training contract as DenseControl.
pub struct TransformerAdapter{network:Network,cutoff:i64,scale:crate::c024_model::TargetScale}
impl TransformerAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:crate::c024_model::TargetScale,rows:&[crate::c024_model::TrainRow],cfg:crate::c024_model::FitConfig)->Result<Self,String>{
  Self::fit_inner(recipe,cutoff,scale,rows,cfg,false)
 }
 pub fn fit_pooled(recipe:Recipe,cutoff:i64,scale:crate::c024_model::TargetScale,rows:&[crate::c024_model::TrainRow],cfg:crate::c024_model::FitConfig,sites:&[&str])->Result<Self,String>{
  crate::c024_model::validate_pooled(rows,sites)?;
  if !matches!(recipe,Recipe::PtC){return Err("recipe not authorized for P06 pooled training".into())}
  Self::fit_inner(recipe,cutoff,scale,rows,cfg,true)
 }
 fn fit_inner(recipe:Recipe,cutoff:i64,scale:crate::c024_model::TargetScale,rows:&[crate::c024_model::TrainRow],cfg:crate::c024_model::FitConfig,pooled:bool)->Result<Self,String>{
  use std::time::{Duration,Instant};
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||(!pooled&&rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin)){return Err("invalid transformer fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{crate::c024_model::valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid training row or cutoff".into())}}
  let mut network=Network::new(recipe,cfg.seed);
  let mut opt=Adam::new(network.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("fit deadline".into())}let r=&rows[i];network.step(&r.input.values,&r.target,&mut opt)?;}
  }
  network.save()?;
  Ok(Self{network,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:crate::c024_model::TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024A\x01").ok_or("bad transformer adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("adapter metadata mismatch".into())}
  Ok(Self{network:Network::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl crate::c024_model::ModelAdapter for TransformerAdapter{
 fn track(&self)->crate::c024_features::Track{self.network.recipe.track()}
 fn parameters(&self)->usize{self.network.parameters()}
 fn predict(&self,input:&crate::c024_model::Input)->Result<crate::c024_model::Forecast,String>{
  crate::c024_model::valid_input(self.track(),input)?;
  if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let (mean,sd)=self.scale.values();let point=self.network.forward(&input.values)?.map(|v|v*sd+mean);
  let f=crate::c024_model::Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024A\x01".to_vec();let (mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.network.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 use crate::c024_model::{ModelAdapter,Input,TrainRow,TargetScale,FitConfig};
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::ItA,Recipe::ItB,Recipe::PtB,Recipe::PtC]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:std::time::Duration::from_secs(30)};
  let m=TransformerAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();
  let b=m.save().unwrap();let z=TransformerAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(TransformerAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(TransformerAdapter::load(&b,r,cutoff,TargetScale::new(11.,2.).unwrap()).is_err());
  assert!(TransformerAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
