//! S04 fixed-capacity learned tile encoders. Parameter order: spatial, temporal,
//! hidden, output; each layer stores output-major weights followed by biases.
use crate::adam::Adam;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Kind{Flat,Spatial,Temporal}
impl Kind{
 pub fn parse(s:&str)->Result<Self,String>{match s{"flat"=>Ok(Self::Flat),"spatial"=>Ok(Self::Spatial),"temporal"=>Ok(Self::Temporal),_=>Err("invalid encoder kind".into())}}
 fn tag(self)->u8{match self{Self::Flat=>0,Self::Spatial=>1,Self::Temporal=>2}}
 fn has_space(self)->bool{self!=Self::Flat}
 fn has_time(self)->bool{self==Self::Temporal}
 fn head(self)->(usize,usize){match self{Self::Flat=>(722,9),Self::Spatial=>(266,22),Self::Temporal=>(230,25)}}
 pub fn parameters(self)->usize{match self{Self::Flat=>6747,Self::Spatial=>6646,Self::Temporal=>6655}}
}
#[derive(Clone,Debug)]
pub struct Encoder{kind:Kind,w:Vec<f64>}
struct Cache{sp:Vec<f64>,tm:Vec<f64>,x:Vec<f64>,h:Vec<f64>,p:[f64;24]}
fn init(w:&mut Vec<f64>,rng:&mut u64,n_in:usize,n_out:usize,fan_in:usize,fan_out:usize){
 let a=(6./(fan_in+fan_out) as f64).sqrt();
 for _ in 0..n_in*n_out{*rng^=*rng<<13;*rng^=*rng>>7;*rng^=*rng<<17;w.push((2.*((*rng>>11) as f64/(1u64<<53) as f64)-1.)*a);}
 w.extend(std::iter::repeat_n(0.,n_out));
}
impl Encoder{
 pub fn new(kind:Kind,seed:u64)->Self{
  let mut rng=seed.max(1);let mut w=Vec::new();
  if kind.has_space(){init(&mut w,&mut rng,54,4,54,36);}
  if kind.has_time(){init(&mut w,&mut rng,8,4,8,8);}
  let(d,h)=kind.head();init(&mut w,&mut rng,d,h,d,h);init(&mut w,&mut rng,h,24,h,24);
  assert_eq!(w.len(),kind.parameters());Self{kind,w}
 }
 pub fn parameters(&self)->usize{self.w.len()}
 fn head_offset(&self)->usize{if self.kind.has_time(){256}else if self.kind.has_space(){220}else{0}}
 fn forward(&self,b:&[f64],tiles:&[f64])->Cache{
  assert_eq!(b.len(),122);assert_eq!(tiles.len(),600);
  let mut sp=vec![];let mut tm=vec![];
  // sp indexing: lag, output channel, y, x.
  if self.kind.has_space(){
   sp.resize(144,0.);
   for l in 0..4{for c in 0..4{for y in 0..3{for x in 0..3{
    let mut v=self.w[216+c];
    for i in 0..6{for dy in 0..3{for dx in 0..3{
     let wi=c*54+i*9+dy*3+dx;let ti=l*150+i*25+(y+dy)*5+x+dx;
     v+=self.w[wi]*tiles[ti];
    }}}sp[l*36+c*9+y*3+x]=v.tanh();
   }}}}
  }
  // tm indexing: ordered lag pair, output channel, spatial position.
  if self.kind.has_time(){
   tm.resize(108,0.);
   for l in 0..3{for c in 0..4{for s in 0..9{
    let mut v=self.w[252+c];
    for dt in 0..2{for i in 0..4{v+=self.w[220+c*8+dt*4+i]*sp[(l+dt)*36+i*9+s];}}
    tm[l*36+c*9+s]=v.tanh();
   }}}
  }
  let mut x=b.to_vec();x.extend_from_slice(match self.kind{Kind::Flat=>tiles,Kind::Spatial=>&sp,Kind::Temporal=>&tm});
  let(d,h)=self.kind.head();let off=self.head_offset();let out=off+d*h+h;
  let hidden:Vec<_>=(0..h).map(|j|(self.w[off+d*h+j]+(0..d).map(|i|self.w[off+j*d+i]*x[i]).sum::<f64>()).tanh()).collect();
  let p=std::array::from_fn(|j|self.w[out+24*h+j]+(0..h).map(|i|self.w[out+j*h+i]*hidden[i]).sum::<f64>());
  Cache{sp,tm,x,h:hidden,p}
 }
 pub fn predict(&self,b:&[f64],tiles:&[f64])->[f64;24]{self.forward(b,tiles).p}
 fn gradient(&self,b:&[f64],tiles:&[f64],target:&[f64;24])->(f64,Vec<f64>){
  let c=self.forward(b,tiles);let mut g=vec![0.;self.w.len()];
  let(d,h)=self.kind.head();let off=self.head_offset();let out=off+d*h+h;
  let mut dh=vec![0.;h];let mut dx=vec![0.;d];let mut loss=0.;
  for j in 0..24{let e=c.p[j]-target[j];loss+=e*e/24.;let delta=2.*e/24.;
   g[out+24*h+j]=delta;for i in 0..h{let k=out+j*h+i;g[k]=delta*c.h[i];dh[i]+=delta*self.w[k];}}
  for j in 0..h{let delta=dh[j]*(1.-c.h[j]*c.h[j]);g[off+d*h+j]=delta;
   for i in 0..d{let k=off+j*d+i;g[k]=delta*c.x[i];dx[i]+=delta*self.w[k];}}
  if self.kind.has_space(){
   let mut ds=vec![0.;144];
   if self.kind.has_time(){
    for l in 0..3{for ch in 0..4{for s in 0..9{
     let j=l*36+ch*9+s;let delta=dx[122+j]*(1.-c.tm[j]*c.tm[j]);g[252+ch]+=delta;
     for dt in 0..2{for i in 0..4{let k=220+ch*8+dt*4+i;let z=(l+dt)*36+i*9+s;g[k]+=delta*c.sp[z];ds[z]+=delta*self.w[k];}}
    }}}
   }else{ds.copy_from_slice(&dx[122..]);}
   for l in 0..4{for ch in 0..4{for y in 0..3{for x in 0..3{
    let j=l*36+ch*9+y*3+x;let delta=ds[j]*(1.-c.sp[j]*c.sp[j]);g[216+ch]+=delta;
    for i in 0..6{for dy in 0..3{for dx in 0..3{let k=ch*54+i*9+dy*3+dx;let z=l*150+i*25+(y+dy)*5+x+dx;g[k]+=delta*tiles[z];}}}
   }}}}
  }(loss,g)
 }
 pub fn step(&mut self,b:&[f64],tiles:&[f64],target:&[f64;24],opt:&mut Adam)->Result<f64,String>{
  if b.len()!=122||tiles.len()!=600||b.iter().chain(tiles).chain(target).any(|v|!v.is_finite()){return Err("invalid encoder row".into())}
  let(loss,g)=self.gradient(b,tiles,target);let norm=g.iter().map(|v|v*v).sum::<f64>().sqrt();
  if !loss.is_finite()||!norm.is_finite(){return Err("nonfinite encoder gradient".into())}
  let scale=if norm>5.{5./norm}else{1.};opt.begin();for (w,g) in self.w.iter_mut().zip(g){opt.update(w,g*scale);}opt.finish();
  if self.w.iter().any(|v|!v.is_finite()){return Err("nonfinite encoder weights".into())}Ok(loss)
 }
 pub fn to_bytes(&self)->Result<Vec<u8>,String>{
  if self.w.iter().any(|v|!v.is_finite()){return Err("nonfinite encoder model".into())}
  let mut b=b"AEVC025E\x01".to_vec();b.push(self.kind.tag());for v in &self.w{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn from_bytes(bytes:&[u8],kind:Kind)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC025E\x01").ok_or("encoder magic")?;
  if b.len()!=1+8*kind.parameters()||b[0]!=kind.tag(){return Err("encoder shape".into())}
  let w:Vec<_>=b[1..].chunks_exact(8).map(|x|f64::from_le_bytes(x.try_into().unwrap())).collect();
  if w.iter().any(|v|!v.is_finite()){return Err("nonfinite encoder model".into())}Ok(Self{kind,w})
 }
}
#[cfg(test)]mod tests{
 use super::*;
 fn data()->(Vec<f64>,Vec<f64>,[f64;24]){((0..122).map(|i|((i as f64)*0.31).sin()).collect(),(0..600).map(|i|((i as f64)*0.17).cos()).collect(),std::array::from_fn(|i|i as f64/24.))}
 #[test]fn gradients_and_reload(){
  let(b,t,y)=data();
  for k in [Kind::Flat,Kind::Spatial,Kind::Temporal]{
   let mut m=Encoder::new(k,42);assert_eq!(m.parameters(),k.parameters());let(_,g)=m.gradient(&b,&t,&y);
   let mut probes=vec![0,m.parameters()-1,m.head_offset(),m.head_offset()+k.head().0*k.head().1];
   if k.has_space(){probes.extend([17,54,215,216,219]);}if k.has_time(){probes.extend([220,227,251,252,255]);}
   for i in probes{let v=m.w[i];let eps=1e-5;m.w[i]=v+eps;let a=m.gradient(&b,&t,&y).0;m.w[i]=v-eps;let z=m.gradient(&b,&t,&y).0;m.w[i]=v;
    let numeric=(a-z)/(2.*eps);assert!((numeric-g[i]).abs()<1e-6*(1.+numeric.abs()),"{k:?} {i}: {numeric} vs {}",g[i]);}
   let mut opt=Adam::new(m.parameters(),0.001);let before=m.predict(&b,&t);assert!(m.step(&b,&t,&y,&mut opt).unwrap().is_finite());assert_ne!(before,m.predict(&b,&t));
   let bytes=m.to_bytes().unwrap();let restored=Encoder::from_bytes(&bytes,k).unwrap();assert_eq!(restored.predict(&b,&t),m.predict(&b,&t));assert!(Encoder::from_bytes(&bytes[..bytes.len()-1],k).is_err());
  }
 }
}
