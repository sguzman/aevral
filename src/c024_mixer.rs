//! Compact TSMixer-style residual block with whole-window affine normalization.
use crate::{adam::Adam,c024_features::Track};
const T:usize=72;
const F:usize=16;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{TmA,TmB}
impl Recipe{
 pub fn track(self)->Track{match self{Self::TmA=>Track::A,Self::TmB=>Track::B}}
 fn channels(self)->usize{match self{Self::TmA=>1,Self::TmB=>10}}
 fn aux(self)->usize{match self{Self::TmA=>8,Self::TmB=>4}}
}
#[derive(Clone)]
pub struct Mixer{pub recipe:Recipe,pub weights:Vec<f64>}
struct Layout{n:usize,c:usize,h:usize,n1:usize,tem:usize,n2:usize,f1:usize,f2:usize,head:usize,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{
 let c=r.channels();let n=T*c;let h=T+r.aux();let n1=0;let tem=2*n;let n2=tem+T*(T+1);let f1=n2+2*n;let f2=f1+F*(c+1);let head=f2+c*(F+1);let end=head+24*(h+1);
 Self{n,c,h,n1,tem,n2,f1,f2,head,end}
 }
}
fn affine(w:&[f64],o:usize,x:&[f64],m:usize)->Vec<f64>{
 let n=x.len();(0..m).map(|j|w[o+n*m+j]+(0..n).map(|i|w[o+j*n+i]*x[i]).sum::<f64>()).collect()
}
fn affine_back(w:&[f64],g:&mut[f64],o:usize,x:&[f64],dy:&[f64])->Vec<f64>{
 let n=x.len();let m=dy.len();let mut dx=vec![0.;n];
 for j in 0..m{g[o+n*m+j]+=dy[j];for i in 0..n{g[o+j*n+i]+=dy[j]*x[i];dx[i]+=w[o+j*n+i]*dy[j];}}dx
}
struct Norm{z:Vec<f64>,y:Vec<f64>,inv:f64}
fn norm(w:&[f64],o:usize,x:&[f64])->Norm{
 let n=x.len();let mean=x.iter().sum::<f64>()/n as f64;
 let inv=(x.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n as f64+1e-5).sqrt().recip();
 let z:Vec<_>=x.iter().map(|v|(v-mean)*inv).collect();let y=(0..n).map(|i|w[o+i]*z[i]+w[o+n+i]).collect();Norm{z,y,inv}
}
fn norm_back(w:&[f64],g:&mut[f64],o:usize,t:&Norm,dy:&[f64])->Vec<f64>{
 let n=dy.len();let mut d=vec![0.;n];
 for i in 0..n{g[o+i]+=dy[i]*t.z[i];g[o+n+i]+=dy[i];d[i]=dy[i]*w[o+i];}
 let mean=d.iter().sum::<f64>()/n as f64;let dot=d.iter().zip(&t.z).map(|(a,b)|a*b).sum::<f64>()/n as f64;
 (0..n).map(|i|t.inv*(d[i]-mean-t.z[i]*dot)).collect()
}
struct Tape{a:Norm,b:Norm,tem:Vec<Vec<f64>>,features:Vec<Vec<f64>>,flat:Vec<f64>}
impl Mixer{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut weights=vec![0.;l.end];let mut state=seed.max(1);
 for o in [l.n1,l.n2]{weights[o..o+l.n].fill(1.);}
 for (o,n,m) in [(l.tem,T,T),(l.f1,l.c,F),(l.f2,F,l.c),(l.head,l.h,24)]{
 let s=(6./(n+m)as f64).sqrt();
 for v in &mut weights[o..o+n*m]{state^=state<<13;state^=state>>7;state^=state<<17;*v=(2.*(state>>11)as f64/(1u64<<53)as f64-1.)*s;}
 }Self{recipe,weights}
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let w=&self.weights;
 if x.len()!=self.recipe.track().width()||w.len()!=l.end||x.iter().chain(w).any(|v|!v.is_finite()){return Err("invalid mixer input".into())}
 let a=norm(w,l.n1,&x[..l.n]);let mut r=x[..l.n].to_vec();let mut tem=Vec::new();
 for c in 0..l.c{
 let v:Vec<_>=(0..T).map(|t|a.y[t*l.c+c]).collect();let p=affine(w,l.tem,&v,T);
 for t in 0..T{r[t*l.c+c]+=p[t].max(0.);}
 tem.push(p);
 }
 let b=norm(w,l.n2,&r);let mut features=Vec::new();
 for t in 0..T{
 let h=affine(w,l.f1,&b.y[t*l.c..(t+1)*l.c],F);
 let act:Vec<_>=h.iter().map(|v|v.max(0.)).collect();let p=affine(w,l.f2,&act,l.c);
 for c in 0..l.c{r[t*l.c+c]+=p[c];}features.push(h);
 }
 let mut flat:Vec<_>=(0..T).map(|t|r[t*l.c]).collect();flat.extend(&x[l.n..]);
 if flat.len()!=l.h||flat.iter().any(|v|!v.is_finite()){return Err("invalid mixer representation".into())}
 Ok(Tape{a,b,tem,features,flat})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{
 let l=Layout::new(self.recipe);let t=self.tape(x)?;let p:[f64;24]=affine(&self.weights,l.head,&t.flat,24).try_into().unwrap();
 if p.iter().any(|v|!v.is_finite()){return Err("nonfinite mixer prediction".into())}Ok(p)
 }
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let w=&self.weights;let t=self.tape(x)?;
 let p=affine(w,l.head,&t.flat,24);let mut loss=0.;let dy:Vec<_>=p.iter().zip(y).map(|(p,y)|{let e=p-y;loss+=e*e/24.;2.*e/24.}).collect();
 let mut g=vec![0.;l.end];let df=affine_back(w,&mut g,l.head,&t.flat,&dy);
 let mut dr=vec![0.;l.n];let mut db=vec![0.;l.n];
 for i in 0..T{dr[i*l.c]=df[i];let act:Vec<_>=t.features[i].iter().map(|v|v.max(0.)).collect();
 let mut dh=affine_back(w,&mut g,l.f2,&act,&dr[i*l.c..(i+1)*l.c]);
 for j in 0..F{if t.features[i][j]<=0.{dh[j]=0.;}}
 let d=affine_back(w,&mut g,l.f1,&t.b.y[i*l.c..(i+1)*l.c],&dh);
 db[i*l.c..(i+1)*l.c].copy_from_slice(&d);
 }
 let d=norm_back(w,&mut g,l.n2,&t.b,&db);for i in 0..l.n{dr[i]+=d[i];}
 let mut da=vec![0.;l.n];
 for c in 0..l.c{
 let v:Vec<_>=(0..T).map(|i|t.a.y[i*l.c+c]).collect();
 let dp:Vec<_>=(0..T).map(|i|if t.tem[c][i]>0.{dr[i*l.c+c]}else{0.}).collect();
 let d=affine_back(w,&mut g,l.tem,&v,&dp);for i in 0..T{da[i*l.c+c]+=d[i];}
 }
 norm_back(w,&mut g,l.n1,&t.a,&da);
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite mixer gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
 let (loss,g)=self.gradient(x,y)?;let n=g.iter().fold(0.0_f64,|a,&b|a.hypot(b));if !n.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if n>5.{5./n}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn gradients_and_learning(){
 for r in [Recipe::TmA,Recipe::TmB]{
 let mut m=Mixer::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);
 let (initial,g)=m.gradient(&x,&y).unwrap();
 for i in [l.n1,l.n1+l.n,l.tem,l.tem+T*T,l.n2,l.n2+l.n,l.f1,l.f1+l.c*F,l.f2,l.f2+F*l.c,l.head,l.end-1]{
 let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;
 assert!(((p-q)/2e-6-g[i]).abs()<3e-6,"{r:?} {i}");
 }
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }
 }
}
