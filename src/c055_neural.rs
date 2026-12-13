//! C055 M01 deterministic float64 neural primitive; no data loading or dev labels.
pub const EPOCHS:usize=6;
pub const BATCH:usize=256;
pub const HIDDEN:usize=12;
pub const INPUTS:usize=44;
pub const L2:f64=0.001;
#[derive(Clone)]
pub struct SplitMix64(pub u64);
impl SplitMix64{
 pub fn next_u64(&mut self)->u64{
  self.0=self.0.wrapping_add(0x9E3779B97F4A7C15);
  let mut z=self.0;
  z=(z^(z>>30)).wrapping_mul(0xBF58476D1CE4E5B9);
  z=(z^(z>>27)).wrapping_mul(0x94D049BB133111EB);
  z^(z>>31)
 }
 pub fn uniform(&mut self)->f64{(self.next_u64()>>11) as f64 * (1.0/9007199254740992.0)}
}
pub fn seed_base(h:usize)->u64{20261212+1000*h as u64}
pub fn glorot(input:usize,output:usize,seed:u64)->Vec<f64>{
 assert!(input>0&&output>0);
 let mut rng=SplitMix64(seed);
 let scale=(6./(input+output) as f64).sqrt();
 (0..input*output).map(|_|(2.*rng.uniform()-1.)*scale).collect()
}
pub fn permutations(h:usize,n:usize)->Vec<Vec<usize>>{
 assert!(n>0);
 let mut rng=SplitMix64(seed_base(h)+100);
 (0..EPOCHS).map(|_|{
  let mut ids:Vec<_>=(0..n).collect();
  for i in (1..n).rev(){
   let j=(rng.next_u64()%(i as u64+1)) as usize;
   ids.swap(i,j);
  }
  ids
 }).collect()
}
// W is row-major input-by-output. Fixed zero bias.
pub fn project(x:&[f64],w:&[f64],output:usize)->Vec<f64>{
 assert!(output>0&&w.len()==x.len()*output);
 let mut u=vec![0.;output];
 for (i,&v) in x.iter().enumerate(){
  for(j,z)in u.iter_mut().enumerate(){*z+=v*w[i*output+j];}
 }
 for v in &mut u{*v=v.tanh();assert!(v.is_finite());}
 u
}
#[derive(Clone)]
pub struct Network{
 pub inputs:usize,pub hidden:usize,pub outputs:usize,
 // W1, b1, W2, b2, all row-major.
 pub params:Vec<f64>,
}
impl Network{
 pub fn new(inputs:usize,hidden:usize,outputs:usize,hidden_seed:u64,output_seed:u64)->Self{
  let mut params=glorot(inputs,hidden,hidden_seed);
  params.extend(std::iter::repeat(0.).take(hidden));
  params.extend(glorot(hidden,outputs,output_seed));
  params.extend(std::iter::repeat(0.).take(outputs));
  Self{inputs,hidden,outputs,params}
 }
 pub fn campaign(h:usize,head:Option<usize>)->Self{
  let base=seed_base(h);
  let (k,seed)=match head{Some(i)=>{assert!(i<6);(1,base+10+i as u64)},None=>(6,base+3)};
  Self::new(INPUTS,HIDDEN,k,base+2,seed)
 }
 fn offsets(&self)->(usize,usize,usize){
  let b1=self.inputs*self.hidden;
  let w2=b1+self.hidden;
  let b2=w2+self.hidden*self.outputs;
  (b1,w2,b2)
 }
 fn forward_into(&self,x:&[f64],u:&mut[f64],p:&mut[f64]){
  assert_eq!(x.len(),self.inputs);
  let (b1,w2,b2)=self.offsets();
  u.fill(0.);
  for (i,&v) in x.iter().enumerate(){
   let w=&self.params[i*self.hidden..(i+1)*self.hidden];
   for (z,&a) in u.iter_mut().zip(w){*z+=v*a;}
  }
  for (j,z) in u.iter_mut().enumerate(){*z=(*z+self.params[b1+j]).tanh();}
  p.fill(0.);
  for (j,&v) in u.iter().enumerate(){
   let w=&self.params[w2+j*self.outputs..w2+(j+1)*self.outputs];
   for (z,&a) in p.iter_mut().zip(w){*z+=v*a;}
  }
  for (k,z) in p.iter_mut().enumerate(){*z+=self.params[b2+k];}
 }
 pub fn predict(&self,x:&[f64])->Vec<f64>{
  let mut u=vec![0.;self.hidden];let mut p=vec![0.;self.outputs];
  self.forward_into(x,&mut u,&mut p);
  assert!(p.iter().all(|v|v.is_finite()));p
 }
 fn regularizer(&self)->f64{
  let (b1,w2,b2)=self.offsets();
  L2*self.params[..b1].iter().chain(&self.params[w2..b2]).map(|v|v*v).sum::<f64>()
 }
 // x/y contain chronological full train matrices, flat row-major.
 // ids selects the current batch; target_cols maps model outputs to y columns.
 pub fn gradient(&self,x:&[f64],y:&[f64],y_width:usize,ids:&[usize],target_cols:&[usize])->Vec<f64>{
  assert!(!ids.is_empty()&&target_cols.len()==self.outputs&&y_width>0);
  let n=x.len()/self.inputs;
  assert_eq!(x.len(),n*self.inputs);assert_eq!(y.len(),n*y_width);
  assert!(target_cols.iter().all(|&j|j<y_width));
  let (b1,w2,b2)=self.offsets();
  let mut g=vec![0.;self.params.len()];
  let mut u=vec![0.;self.hidden];let mut p=vec![0.;self.outputs];
  let mut e=vec![0.;self.outputs];let mut d=vec![0.;self.hidden];
  let scale=2./(ids.len()*self.outputs) as f64;
  // All gradients computed from unchanged pre-update parameters.
  for &i in ids{
   let row=&x[i*self.inputs..(i+1)*self.inputs];
   self.forward_into(row,&mut u,&mut p);
   for k in 0..self.outputs{
    e[k]=(p[k]-y[i*y_width+target_cols[k]])*scale;
    g[b2+k]+=e[k];
   }
   for j in 0..self.hidden{
    let mut back=0.;
    for k in 0..self.outputs{
     let at=w2+j*self.outputs+k;
     g[at]+=u[j]*e[k];
     back+=e[k]*self.params[at];
    }
    d[j]=back*(1.-u[j]*u[j]);
    g[b1+j]+=d[j];
   }
   for (j,&v) in row.iter().enumerate(){
    let gg=&mut g[j*self.hidden..(j+1)*self.hidden];
    for(z,&a)in gg.iter_mut().zip(&d){*z+=v*a;}
   }
  }
  for j in (0..b1).chain(w2..b2){g[j]+=2.*L2*self.params[j];}
  assert!(g.iter().all(|v|v.is_finite()));g
 }
 pub fn objective(&self,x:&[f64],y:&[f64],y_width:usize,target_cols:&[usize])->f64{
  let n=x.len()/self.inputs;
  assert!(n>0&&x.len()==n*self.inputs&&y.len()==n*y_width&&target_cols.len()==self.outputs);
  let mut u=vec![0.;self.hidden];let mut p=vec![0.;self.outputs];let mut sum=0.;
  for (i,row) in x.chunks_exact(self.inputs).enumerate(){
   self.forward_into(row,&mut u,&mut p);
   for k in 0..self.outputs{let e=p[k]-y[i*y_width+target_cols[k]];sum+=e*e;}
  }
  let v=sum/(n*self.outputs) as f64+self.regularizer();
  assert!(v.is_finite());v
 }
 pub fn train(&mut self,x:&[f64],y:&[f64],y_width:usize,target_cols:&[usize],orders:&[Vec<usize>])->Vec<(usize,f64)>{
  let n=x.len()/self.inputs;assert!(n>0&&orders.len()==EPOCHS);
  let mut adam=Adam::new(self.params.len());
  let mut epochs=Vec::with_capacity(EPOCHS);
  for order in orders{
   assert_eq!(order.len(),n);
   // Exact bijection ensures no dropped/duplicated training samples.
   let mut seen=vec![false;n];
   for &i in order{assert!(i<n&&!seen[i]);seen[i]=true;}
   for batch in order.chunks(BATCH){
    let g=self.gradient(x,y,y_width,batch,target_cols);
    adam.step(&mut self.params,&g);
   }
   epochs.push((adam.steps,self.objective(x,y,y_width,target_cols)));
  }
  assert_eq!(adam.steps,EPOCHS*((n+BATCH-1)/BATCH));
  epochs
 }
}
pub struct Adam{m:Vec<f64>,v:Vec<f64>,b1pow:f64,b2pow:f64,pub steps:usize}
impl Adam{
 pub fn new(n:usize)->Self{assert!(n>0);Self{m:vec![0.;n],v:vec![0.;n],b1pow:1.,b2pow:1.,steps:0}}
 pub fn step(&mut self,p:&mut[f64],g:&[f64]){
  assert_eq!(p.len(),self.m.len());assert_eq!(p.len(),g.len());
  self.steps+=1;self.b1pow*=0.9;self.b2pow*=0.999;
  for j in 0..p.len(){
   self.m[j]=0.9*self.m[j]+0.1*g[j];
   self.v[j]=0.999*self.v[j]+0.001*g[j]*g[j];
   let m=self.m[j]/(1.-self.b1pow);let v=self.v[j]/(1.-self.b2pow);
   p[j]-=0.003*m/(v.sqrt()+1e-8);
   assert!(p[j].is_finite()&&self.m[j].is_finite()&&self.v[j].is_finite());
  }
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn known_vectors(){
  let mut s=SplitMix64(0);
  assert_eq!([s.next_u64(),s.next_u64(),s.next_u64()],[0xe220a8397b1dcdaf,0x6e789e6aa1b965f4,0x06c45d188009454f]);
  let p=permutations(1,257);assert_eq!(p,permutations(1,257));assert_ne!(p[0],p[1]);
  for mut v in p{v.sort_unstable();assert_eq!(v,(0..257).collect::<Vec<_>>());}
 }
 #[test]fn shared_initialization(){
  let a=Network::campaign(6,None);assert_eq!(a.params.len(),618);
  for i in 0..6{
   let b=Network::campaign(6,Some(i));assert_eq!(b.params.len(),553);
   assert_eq!(a.params[..540],b.params[..540]);
  }
  assert_eq!(glorot(44,16,seed_base(6)+1).len(),704);
 }
 #[test]fn all_parameter_gradient(){
  let a=Network::new(2,3,2,4,5);
  let x=[0.2,-0.7,0.8,0.1,-0.4,0.9];
  let y=[0.3,-0.4,0.7,0.6,-0.2,0.1];
  let g=a.gradient(&x,&y,2,&[0,1,2],&[0,1]);
  for j in 0..a.params.len(){
   let(mut plus,mut minus)=(a.clone(),a.clone());
   plus.params[j]+=1e-5;minus.params[j]-=1e-5;
   let num=(plus.objective(&x,&y,2,&[0,1])-minus.objective(&x,&y,2,&[0,1]))/2e-5;
   assert!((num-g[j]).abs()<=1e-7+1e-6*g[j].abs());
  }
 }
 #[test]fn adam_two_steps(){
  let mut a=Adam::new(2);let mut p=[1.,-1.];
  a.step(&mut p,&[2.,-3.]);
  let p1=1.-0.003*2./(2.+1e-8);
  let q1=-1.+0.003*3./(3.+1e-8);
  assert!((p[0]-p1).abs()<1e-14&&(p[1]-q1).abs()<1e-14);
  a.step(&mut p,&[-1.,1.]);
  let m1=(0.9*0.2-0.1)/(1.-0.9*0.9);
  let v1=(0.999*0.004+0.001)/(1.-0.999*0.999);
  let m2=(0.9*(-0.3)+0.1)/(1.-0.9*0.9);
  let v2=(0.999*0.009+0.001)/(1.-0.999*0.999);
  assert!((p[0]-(p1-0.003*m1/(f64::sqrt(v1)+1e-8))).abs()<1e-14);
  assert!((p[1]-(q1-0.003*m2/(f64::sqrt(v2)+1e-8))).abs()<1e-14);
  assert_eq!(a.steps,2);
 }
 #[test]fn partial_batch_and_determinism(){
  let x:Vec<_>=(0..514).map(|i|(i%13)as f64/13.).collect();
  let y:Vec<_>=(0..257).map(|i|(i%7)as f64/7.).collect();
  let mut a=Network::new(2,3,1,4,5);let mut b=a.clone();
  let orders=permutations(1,257);
  let e=a.train(&x,&y,1,&[0],&orders);
  let f=b.train(&x,&y,1,&[0],&orders);
  assert_eq!(e,f);assert_eq!(a.params,b.params);
  assert_eq!(e.iter().map(|x|x.0).collect::<Vec<_>>(),vec![2,4,6,8,10,12]);
 }
}
