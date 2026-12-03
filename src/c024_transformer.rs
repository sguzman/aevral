//! Small fully trainable C024 encoder. Explicit reverse-mode derivatives.
pub const D:usize=8;
const F:usize=16;
pub type Token=[f64;D];
#[derive(Clone,Debug)]
pub struct Encoder{pub weights:Vec<f64>}
const Q:usize=0;
const K:usize=72;
const V:usize=144;
const O:usize=216;
const N1:usize=288;
const FF1:usize=304;
const FF2:usize=448;
const N2:usize=584;
pub const PARAMETERS:usize=600;
fn affine(w:&[f64],offset:usize,x:&[f64],n:usize)->Vec<f64>{
 (0..n).map(|j|w[offset+n*x.len()+j]+(0..x.len()).map(|i|w[offset+j*x.len()+i]*x[i]).sum::<f64>()).collect()
}
fn affine_back(w:&[f64],g:&mut[f64],offset:usize,x:&[f64],dy:&[f64])->Vec<f64>{
 let mut dx=vec![0.;x.len()];
 for(j,&v)in dy.iter().enumerate(){g[offset+dy.len()*x.len()+j]+=v;for(i,&u)in x.iter().enumerate(){let k=offset+j*x.len()+i;g[k]+=v*u;dx[i]+=w[k]*v;}}dx
}
fn norm(w:&[f64],offset:usize,x:Token)->(Token,Token,f64){
 let mean=x.iter().sum::<f64>()/D as f64;
 let inv=(x.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/D as f64+1e-5).sqrt().recip();
 let z=x.map(|v|(v-mean)*inv);
 (std::array::from_fn(|i|z[i]*w[offset+i]+w[offset+D+i]),z,inv)
}
fn norm_back(w:&[f64],g:&mut[f64],offset:usize,z:Token,inv:f64,dy:Token)->Token{
 let dz:Token=std::array::from_fn(|i|{g[offset+i]+=dy[i]*z[i];g[offset+D+i]+=dy[i];dy[i]*w[offset+i]});
 let mean=dz.iter().sum::<f64>()/D as f64;
 let dot=dz.iter().zip(z).map(|(a,b)|a*b).sum::<f64>()/D as f64;
 std::array::from_fn(|i|inv*(dz[i]-mean-z[i]*dot))
}
fn gelu(x:f64)->(f64,f64){
 let c=(2./std::f64::consts::PI).sqrt();let t=(c*(x+0.044715*x*x*x)).tanh();
 (0.5*x*(1.+t),0.5*(1.+t)+0.5*x*(1.-t*t)*c*(1.+3.*0.044715*x*x))
}
struct Tape{q:Vec<Token>,k:Vec<Token>,v:Vec<Token>,p:Vec<f64>,att:Vec<Token>,n1:Vec<Token>,z1:Vec<Token>,i1:Vec<f64>,pre:Vec<[f64;F]>,act:Vec<[f64;F]>,z2:Vec<Token>,i2:Vec<f64>,out:Vec<Token>}
impl Encoder{
 pub fn new(seed:u64)->Self{
  let mut state=seed.max(1);let mut w=vec![0.;PARAMETERS];
  for (o,i,j) in [(Q,D,D),(K,D,D),(V,D,D),(O,D,D),(FF1,D,F),(FF2,F,D)]{
   let scale=(6./(i+j)as f64).sqrt();
   for v in &mut w[o..o+i*j]{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*scale;}
  }
  for o in [N1,N2]{w[o..o+D].fill(1.);}
  Self{weights:w}
 }
 fn tape(&self,x:&[Token])->Result<Tape,String>{
  let w=&self.weights;let n=x.len();
  if w.len()!=PARAMETERS||w.iter().any(|v|!v.is_finite())||n==0||n>14||x.iter().flatten().any(|v|!v.is_finite()){return Err("invalid encoder input".into())}
  let project=|o|x.iter().map(|t|affine(w,o,t,D).try_into().unwrap()).collect::<Vec<Token>>();
  let(q,k,v)=(project(Q),project(K),project(V));
  let mut p=vec![0.;2*n*n];let mut att=vec![[0.;D];n];
  for h in 0..2{for i in 0..n{
   let a=h*4;let row=&mut p[(h*n+i)*n..(h*n+i+1)*n];
   for j in 0..n{row[j]=(a..a+4).map(|d|q[i][d]*k[j][d]).sum::<f64>()*0.5;}
   let max=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);let mut sum=0.;
   for u in row.iter_mut(){*u=(*u-max).exp();sum+=*u;}
   for j in 0..n{row[j]/=sum;for d in a..a+4{att[i][d]+=row[j]*v[j][d];}}
  }}
  let mut t=Tape{q,k,v,p,att,n1:vec![],z1:vec![],i1:vec![],pre:vec![],act:vec![],z2:vec![],i2:vec![],out:vec![]};
  for i in 0..n{
   let a=affine(w,O,&t.att[i],D);
   let (y,z,inv)=norm(w,N1,std::array::from_fn(|d|a[d]+x[i][d]));
   let pre:[f64;F]=affine(w,FF1,&y,F).try_into().unwrap();let act=pre.map(|v|gelu(v).0);
   let b=affine(w,FF2,&act,D);
   let (out,z2,i2)=norm(w,N2,std::array::from_fn(|d|b[d]+y[d]));
   t.n1.push(y);t.z1.push(z);t.i1.push(inv);t.pre.push(pre);t.act.push(act);t.z2.push(z2);t.i2.push(i2);t.out.push(out);
  }
  if t.out.iter().flatten().any(|v|!v.is_finite()){return Err("nonfinite encoder output".into())}Ok(t)
 }
 pub fn forward(&self,x:&[Token])->Result<Vec<Token>,String>{Ok(self.tape(x)?.out)}
 /// Recompute deterministic forward tape; accumulate shared parameter gradients.
 pub fn backward(&self,x:&[Token],dy:&[Token],g:&mut[f64])->Result<Vec<Token>,String>{
  if dy.len()!=x.len()||g.len()!=PARAMETERS||dy.iter().flatten().any(|v|!v.is_finite()){return Err("invalid encoder adjoint".into())}
  let t=self.tape(x)?;let w=&self.weights;let n=x.len();
  let mut dx=vec![[0.;D];n];let mut da=dx.clone();let mut dq=dx.clone();let mut dk=dx.clone();let mut dv=dx.clone();
  for i in 0..n{
   let d=norm_back(w,g,N2,t.z2[i],t.i2[i],dy[i]);
   let df=affine_back(w,g,FF2,&t.act[i],&d);
   let dp:[f64;F]=std::array::from_fn(|j|df[j]*gelu(t.pre[i][j]).1);
   let dn=affine_back(w,g,FF1,&t.n1[i],&dp);
   let dr=norm_back(w,g,N1,t.z1[i],t.i1[i],std::array::from_fn(|j|d[j]+dn[j]));
   dx[i]=dr;da[i]=affine_back(w,g,O,&t.att[i],&dr).try_into().unwrap();
  }
  for h in 0..2{for i in 0..n{
   let a=h*4;let p=&t.p[(h*n+i)*n..(h*n+i+1)*n];
   let dp:Vec<_>=(0..n).map(|j|(a..a+4).map(|d|da[i][d]*t.v[j][d]).sum::<f64>()).collect();
   let mean=p.iter().zip(&dp).map(|(a,b)|a*b).sum::<f64>();
   for j in 0..n{let ds=p[j]*(dp[j]-mean)*0.5;
    for d in a..a+4{dq[i][d]+=ds*t.k[j][d];dk[j][d]+=ds*t.q[i][d];dv[j][d]+=p[j]*da[i][d];}
   }
  }}
  for i in 0..n{for (o,d) in [(Q,dq[i]),(K,dk[i]),(V,dv[i])]{let a=affine_back(w,g,o,&x[i],&d);for j in 0..D{dx[i][j]+=a[j];}}}
  if dx.iter().flatten().chain(g.iter()).any(|v|!v.is_finite()){return Err("nonfinite encoder gradient".into())}Ok(dx)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn all_parameters_and_input_gradient(){
  let m=Encoder::new(42);let x:Vec<Token>=(0..3).map(|i|std::array::from_fn(|j|((i*7+j*3)%13)as f64/7.-1.)).collect();
  let dy:Vec<Token>=(0..3).map(|i|std::array::from_fn(|j|((i*3+j*5)%11)as f64/9.-0.4)).collect();
  let loss=|m:&Encoder,x:&[Token]|m.forward(x).unwrap().iter().flatten().zip(dy.iter().flatten()).map(|(a,b)|a*b).sum::<f64>();
  let mut g=vec![0.;PARAMETERS];let dx=m.backward(&x,&dy,&mut g).unwrap();let eps=1e-6;
  for i in 0..PARAMETERS{let mut p=m.clone();let mut q=m.clone();p.weights[i]+=eps;q.weights[i]-=eps;let num=(loss(&p,&x)-loss(&q,&x))/(2.*eps);assert!((num-g[i]).abs()<2e-6,"parameter {i}: {num} vs {}",g[i]);}
  for i in 0..x.len(){for j in 0..D{let mut p=x.clone();let mut q=x.clone();p[i][j]+=eps;q[i][j]-=eps;let num=(loss(&m,&p)-loss(&m,&q))/(2.*eps);assert!((num-dx[i][j]).abs()<2e-6);}}
 }
 #[test]fn nondegenerate_two_head_reference(){
  // Independent closed-form fixture: identity Q/K/V/O, zero FF,
  // two tokens with deliberately different head logits.
  let mut m=Encoder{weights:vec![0.;PARAMETERS]};
  for o in [Q,K,V,O]{for j in 0..8{m.weights[o+j*8+j]=1.;}}
  for o in [N1,N2]{m.weights[o..o+8].fill(1.);}
  let x=[[2.,0.,0.,0.,0.,1.,0.,0.],[0.,1.,0.,0.,2.,0.,0.,0.]];
  let out=m.forward(&x).unwrap();
  // Each pair is (self logit, other logit), dot products / sqrt(4).
  let probs=[[(2.0_f64).exp()/((2.0_f64).exp()+1.),(0.5_f64).exp()/((0.5_f64).exp()+1.)],[(0.5_f64).exp()/((0.5_f64).exp()+1.),(2.0_f64).exp()/((2.0_f64).exp()+1.)]];
  for i in 0..2{
   let [p,q]=probs[i];
   let mut v:[f64;8]=std::array::from_fn(|j|{let a=if j<4{p}else{q};(1.+a)*x[i][j]+(1.-a)*x[1-i][j]});
   for _ in 0..2{
    let mean=v.iter().sum::<f64>()/8.;
    let variance=v.iter().map(|z|z*z).sum::<f64>()/8.-mean*mean;
    v=v.map(|z|(z-mean)/(variance+1e-5).sqrt());
   }
   for j in 0..8{assert!((out[i][j]-v[j]).abs()<1e-12,"token {i} dimension {j}");}
  }
 }
 #[test]fn zero_affine_reference(){
  let mut m=Encoder{weights:vec![0.;PARAMETERS]};for o in [N1,N2]{m.weights[o..o+D].fill(1.);}
  let x=[[-3.5,-2.5,-1.5,-0.5,0.5,1.5,2.5,3.5]];
  let y=m.forward(&x).unwrap();let denom=(5.25_f64+1e-5).sqrt()*(5.25/(5.25+1e-5)+1e-5_f64).sqrt();
  for j in 0..D{assert!((y[0][j]-x[0][j]/denom).abs()<1e-12);}
 }
}
