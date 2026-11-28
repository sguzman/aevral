//! C021 frozen load/calendar transforms, ridge solver and neural candidate dispatch.
use crate::{electricity::{Grid,Split,HISTORY,HORIZON},weather,dense::Dense,recurrent::{Kind as RKind,Recurrent},convolution::{Kind as CKind,Temporal},attention::Attention,architecture::Model,adam::Adam};
use std::time::Instant;
pub const SEED:u64=42;
pub const FIT_LIMIT:u64=45*60;
#[derive(Clone,Copy,Debug)]
pub struct Recipe{pub id:&'static str,pub width:usize,pub residual:bool,pub epochs:usize}
pub fn recipe(id:&str)->Result<Recipe,String>{
 let (id,width,residual,epochs)=match id{
  "L01"=>("L01",176,false,0),"L02"=>("L02",176,true,0),
  "D01"=>("D01",80,false,12),"D02"=>("D02",176,false,12),"D03"=>("D03",176,true,12),
  "R01"=>("R01",80,false,8),"R02"=>("R02",80,false,8),"R03"=>("R03",80,false,8),
  "C01"=>("C01",80,false,8),"C02"=>("C02",80,false,8),"A01"=>("A01",80,false,8),
  "T01"=>("T01",176,true,0),"T02"=>("T02",176,true,0),"T03"=>("T03",176,true,0),
  _=>return Err(format!("unknown C021 recipe {id}"))
 };Ok(Recipe{id,width,residual,epochs})
}
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct Scale{pub n:usize,pub mean:f64,pub sd:f64}
impl Scale{
 pub fn fit(grid:&Grid,cutoff:i64)->Result<Self,String>{
  let mut n=0;let mut mean=0.;let mut m2=0.;
  for(i,h)in grid.hours.iter().enumerate(){if grid.start+i as i64*60>=cutoff{break}
   if let Some(v)=h.demand{n+=1;let delta=v-mean;mean+=delta/n as f64;m2+=delta*(v-mean);}
  }
  if n==0{return Err("empty scaling cohort".into())}
  let sd=(m2/n as f64).sqrt();if !sd.is_finite()||sd<=0.{return Err("invalid training load scale".into())}
  Ok(Self{n,mean,sd})
 }
 pub fn x(self,grid:&Grid,i:usize,r:Recipe)->Vec<f64>{
  let history=grid.history(i);let k=r.width-8;
  assert!(k==72||k==HISTORY);
  let mut x=history[HISTORY-k..].iter().map(|v|(v-self.mean)/self.sd).collect::<Vec<_>>();
  let c=crate::electricity::calendar(grid.start+i as i64*60);
  x.extend(c[..6].iter().copied());x.extend([c[7],c[8]]);assert_eq!(x.len(),r.width);x
 }
 pub fn y(self,grid:&Grid,i:usize,r:Recipe)->[f64;HORIZON]{
  let y=grid.target(i);let d=grid.daily(i);
  std::array::from_fn(|j|(y[j]-if r.residual{d[j]}else{self.mean})/self.sd)
 }
 pub fn invert(self,p:[f64;HORIZON],daily:[f64;HORIZON],r:Recipe)->[f64;HORIZON]{
  std::array::from_fn(|j|p[j]*self.sd+if r.residual{daily[j]}else{self.mean})
 }
}
pub struct Row{pub index:usize,pub x:Vec<f64>,pub y:[f64;HORIZON]}
pub fn training_rows(grid:&Grid,origins:&[(usize,Split)],r:Recipe,scale:Scale,refit:bool)->Vec<Row>{
 origins.iter().filter(|(_,s)|*s==Split::Train||(refit&&*s==Split::Validation)).map(|&(i,_)|Row{index:i,x:scale.x(grid,i,r),y:scale.y(grid,i,r)}).collect()
}
pub fn cutoff(refit:bool)->i64{weather::minute(if refit{"2024-01-01 00:00"}else{"2022-01-01 00:00"}).unwrap()}
fn guard(start:Instant)->Result<(),String>{if start.elapsed().as_secs()>=FIT_LIMIT{Err("45-minute fit guard".into())}else{Ok(())}}
#[derive(Clone,Debug)]
pub struct Ridge{width:usize,weights:Vec<[f64;24]>}
impl Ridge{
 pub fn fit(rows:&[Row],width:usize,start:Instant)->Result<Self,String>{
  if rows.is_empty(){return Err("empty ridge fit".into())}
  let n=width+1;let mut gram=vec![0.;n*n];let mut rhs=vec![[0.;24];n];
  for (k,r) in rows.iter().enumerate(){
   if k%128==0{guard(start)?}
   if r.x.len()!=width{return Err("ridge shape mismatch".into())}
   for i in 0..n{
    let a=if i==width{1.}else{r.x[i]};
    for j in 0..=i{let b=if j==width{1.}else{r.x[j]};gram[i*n+j]+=a*b;}
    for h in 0..24{rhs[i][h]+=a*r.y[h];}
   }
  }
  let lambda=0.01*rows.len()as f64;
  for i in 0..width{gram[i*n+i]+=lambda;}
  // Lower triangle becomes Cholesky factor L, with unpenalized intercept.
  for i in 0..n{for j in 0..=i{
   let v=gram[i*n+j]-(0..j).map(|k|gram[i*n+k]*gram[j*n+k]).sum::<f64>();
   if i==j{if !v.is_finite()||v<=0.{return Err("ridge matrix not SPD".into())}gram[i*n+j]=v.sqrt();}
   else{gram[i*n+j]=v/gram[j*n+j];}
  }}
  for h in 0..24{
   for i in 0..n{rhs[i][h]=(rhs[i][h]-(0..i).map(|j|gram[i*n+j]*rhs[j][h]).sum::<f64>())/gram[i*n+i];}
   for i in (0..n).rev(){rhs[i][h]=(rhs[i][h]-(i+1..n).map(|j|gram[j*n+i]*rhs[j][h]).sum::<f64>())/gram[i*n+i];}
  }
  if rhs.iter().flatten().any(|v|!v.is_finite()){return Err("nonfinite ridge parameters".into())}
  Ok(Self{width,weights:rhs})
 }
 pub fn predict(&self,x:&[f64])->[f64;24]{
  assert_eq!(x.len(),self.width);
  std::array::from_fn(|h|self.weights[self.width][h]+x.iter().enumerate().map(|(i,&v)|v*self.weights[i][h]).sum::<f64>())
 }
 pub fn parameters(&self)->usize{(self.width+1)*24}
 pub fn to_bytes(&self)->Vec<u8>{let mut b=b"AEVEC21R\x01".to_vec();b.extend((self.width as u32).to_le_bytes());for v in self.weights.iter().flatten(){b.extend(v.to_le_bytes());}b}
 pub fn from_bytes(b:&[u8],width:usize)->Result<Self,String>{
  let b=b.strip_prefix(b"AEVEC21R\x01").ok_or("ridge format")?;
  if width>176||b.len()!=4+(width+1)*24*8||u32::from_le_bytes(b[..4].try_into().unwrap())as usize!=width{return Err("ridge shape".into())}
  let mut weights=vec![[0.;24];width+1];
  for(v,bytes)in weights.iter_mut().flatten().zip(b[4..].chunks_exact(8)){*v=f64::from_le_bytes(bytes.try_into().unwrap());if !v.is_finite(){return Err("nonfinite ridge artifact".into())}}
  Ok(Self{width,weights})
 }
}
pub enum Learned{Ridge(Ridge),Neural(Model)}
impl Learned{
 pub fn fit(r:Recipe,rows:&[Row],start:Instant)->Result<Self,String>{
  if r.id.starts_with('L'){return Ok(Self::Ridge(Ridge::fit(rows,r.width,start)?))}
  let mut m=match r.id{
   "D01"|"D02"|"D03"=>Model::Dense(Dense::new(&[r.width,64,24],SEED)),
   "R01"=>Model::Recurrent(Recurrent::new(RKind::Rnn,SEED)),
   "R02"=>Model::Recurrent(Recurrent::new(RKind::Gru,SEED)),
   "R03"=>Model::Recurrent(Recurrent::new(RKind::Lstm,SEED)),
   "C01"=>Model::Temporal(Temporal::new(CKind::Cnn,SEED)),
   "C02"=>Model::Temporal(Temporal::new(CKind::Tcn,SEED)),
   "A01"=>Model::Attention(Attention::new(SEED)),
   _=>return Err("native boosting requires separate adapter".into())
  };
  let mut opt=Adam::new(m.parameters(),0.001);let mut ids=(0..rows.len()).collect::<Vec<_>>();let mut state=SEED;
  for epoch in 0..r.epochs{
   shuffle(&mut ids,&mut state);
   let mut loss=0.;
   for(k,&j)in ids.iter().enumerate(){if k%128==0{guard(start)?}
    let (l,_)=m.adam_step(&rows[j].x,&rows[j].y,&mut opt);
    if !l.is_finite(){return Err(format!("nonfinite loss epoch {}",epoch+1))}loss+=l;
   }
   println!("epoch,{},{},{:.12}",r.id,epoch+1,loss/rows.len()as f64);
  }
  Ok(Self::Neural(m))
 }
 pub fn predict(&self,x:&[f64])->[f64;24]{match self{Self::Ridge(m)=>m.predict(x),Self::Neural(m)=>m.predict(x)}}
 pub fn parameters(&self)->usize{match self{Self::Ridge(m)=>m.parameters(),Self::Neural(m)=>m.parameters()}}
 // Sequence-model serializers are only required if selected as finalists.
 pub fn artifact(&self)->Result<Option<Vec<u8>>,String>{match self{
  Self::Ridge(m)=>Ok(Some(m.to_bytes())),
  Self::Neural(Model::Dense(m))=>Ok(Some(m.to_bytes()?)),
  _=>Ok(None)
 }}
 pub fn reload(r:Recipe,b:&[u8])->Result<Self,String>{match r.id{
  "L01"|"L02"=>Ok(Self::Ridge(Ridge::from_bytes(b,r.width)?)),
  "D01"|"D02"|"D03"=>Ok(Self::Neural(Model::Dense(Dense::from_bytes(b,&[r.width,64,24])?))),
  _=>Err("no validation serialization adapter".into())
 }}
}
fn shuffle(ids:&mut[usize],state:&mut u64){for i in (1..ids.len()).rev(){*state^=*state<<13;*state^=*state>>7;*state^=*state<<17;ids.swap(i,(*state%(i as u64+1))as usize);}}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn ridge_intercept_unpenalized_and_roundtrip(){
  let rows=(0..32).map(|i|Row{index:i,x:vec![0.],y:[7.;24]}).collect::<Vec<_>>();
  let m=Ridge::fit(&rows,1,Instant::now()).unwrap();let p=m.predict(&[0.]);assert!((p[0]-7.).abs()<1e-12);assert_eq!(p,Ridge::from_bytes(&m.to_bytes(),1).unwrap().predict(&[0.]));assert!(Ridge::from_bytes(&m.to_bytes(),2).is_err());
 }
 #[test]fn causal_transform(){use crate::electricity::Hour;
  let g=Grid{start:weather::minute("2020-01-01 00:00").unwrap(),hours:(0..300).map(|i|Hour{demand:Some(10000.+i as f64),operator:Some(99999.)}).collect()};
  let s=Scale{n:1,mean:10000.,sd:1.};let i=200;
  let a=s.x(&g,i,recipe("D01").unwrap());let b=s.x(&g,i,recipe("D03").unwrap());assert_eq!(&a[..72],&b[96..168]);assert_eq!(a[71],198.);assert_eq!(b[0],31.);assert_eq!(a[72..],b[168..]);
  let r=recipe("L02").unwrap();assert_eq!(s.invert(s.y(&g,i,r),g.daily(i),r),g.target(i));assert_eq!(s.invert(s.y(&g,i,recipe("L01").unwrap()),g.daily(i),recipe("L01").unwrap()),g.target(i));
  let q=Scale::fit(&g,g.start+60*100).unwrap();assert_eq!(q.n,100);assert!((q.mean-10049.5).abs()<1e-9);
 }
 #[test]fn recipe_shapes_and_shuffle(){for id in ["L01","L02","D01","D02","D03","R01","R02","R03","C01","C02","A01","T01","T02","T03"]{assert!([80,176].contains(&recipe(id).unwrap().width))}let mut a=(0..100).collect::<Vec<_>>();let mut b=a.clone();shuffle(&mut a,&mut 42);shuffle(&mut b,&mut 42);assert_eq!(a,b);a.sort_unstable();assert_eq!(a,(0..100).collect::<Vec<_>>());}
}
