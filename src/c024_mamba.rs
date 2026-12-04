//! Independent compact CPU Mamba-1 selective-scan weather forecaster.
use crate::{adam::Adam,c024_features::Track};
const V:usize=10;const H:usize=4;const I:usize=8;const N:usize=4;const S:usize=I*N;const K:usize=4;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{MbB,MbC}
impl Recipe{
 pub fn track(self)->Track{match self{Self::MbB=>Track::B,Self::MbC=>Track::C}}
 fn hours(self)->usize{match self{Self::MbB=>72,Self::MbC=>168}}
}
#[derive(Clone,Copy)]
struct Aff{off:usize,n:usize,m:usize}
impl Aff{
 fn alloc(o:&mut usize,n:usize,m:usize)->Self{let a=Self{off:*o,n,m};*o+=m*(n+1);a}
 fn f(self,w:&[f64],x:&[f64],y:&mut[f64]){
 for j in 0..self.m{let mut s=w[self.off+self.n*self.m+j];for i in 0..self.n{s+=w[self.off+j*self.n+i]*x[i];}y[j]=s;}
 }
 fn b(self,w:&[f64],g:&mut[f64],x:&[f64],dy:&[f64],dx:&mut[f64]){
 for j in 0..self.m{g[self.off+self.n*self.m+j]+=dy[j];for i in 0..self.n{let k=self.off+j*self.n+i;g[k]+=dy[j]*x[i];dx[i]+=dy[j]*w[k];}}
 }
 fn init(self,w:&mut[f64],rng:&mut u64){let s=(6./(self.n+self.m)as f64).sqrt();for v in &mut w[self.off..self.off+self.n*self.m]{*v=rand(rng)*s;}}
}
fn rand(s:&mut u64)->f64{*s^=*s<<13;*s^=*s>>7;*s^=*s<<17;2.*(*s>>11)as f64/(1u64<<53)as f64-1.}


fn sigmoid(x:f64)->f64{if x>=0.{1./(1.+(-x).exp())}else{let e=x.exp();e/(1.+e)}}
fn silu(x:f64)->f64{x*sigmoid(x)}
fn dsilu(x:f64)->f64{let s=sigmoid(x);s+x*s*(1.-s)}
fn softplus(x:f64)->f64{x.max(0.)+(-x.abs()).exp().ln_1p()}
#[derive(Clone,Copy)]
struct Scan{a:f64,h:f64}
fn scan(prev:f64,dt:f64,decay:f64,b:f64,u:f64)->Scan{
 let a=(-dt*decay).exp();Scan{a,h:a*prev+dt*b*u}
}
// Returns adjoints for previous state, dt, log decay, B and u respectively.
fn scan_backward(s:Scan,prev:f64,dt:f64,decay:f64,b:f64,u:f64,g:f64)->[f64;5]{
 [g*s.a,g*(-decay*s.a*prev+b*u),-g*dt*decay*s.a*prev,g*dt*u,g*dt*b]
}
struct Layout{stem:Aff,input:Aff,conv:usize,select:Aff,dt:Aff,log_a:usize,skip:usize,out:Aff,head:Aff,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let mut o=0;let stem=Aff::alloc(&mut o,V,H);let input=Aff::alloc(&mut o,H,2*I);let conv=o;o+=I*(K+1);let select=Aff::alloc(&mut o,I,1+2*N);let dt=Aff::alloc(&mut o,1,I);let log_a=o;o+=S;let skip=o;o+=I;let out=Aff::alloc(&mut o,I,H);let head=Aff::alloc(&mut o,r.hours()*H+4,24);Self{stem,input,conv,select,dt,log_a,skip,out,head,end:o}}
}
#[derive(Clone)]
pub struct Mamba{pub recipe:Recipe,pub weights:Vec<f64>}
struct Tape{stem:Vec<f64>,xz:Vec<f64>,conv:Vec<f64>,u:Vec<f64>,sel:Vec<f64>,raw_dt:Vec<f64>,dt:Vec<f64>,decay:[f64;S],state:Vec<f64>,a:Vec<f64>,y:Vec<f64>,gated:Vec<f64>,flat:Vec<f64>,point:[f64;24]}
impl Mamba{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut w=vec![0.;l.end];let mut rng=seed.max(1);
 for a in [l.stem,l.input,l.select,l.out,l.head]{a.init(&mut w,&mut rng);}
 for j in 0..I{let o=l.conv+j*(K+1);for v in &mut w[o..o+K]{*v=rand(&mut rng)*(3.0/K as f64).sqrt();}
 w[l.dt.off+j]=rand(&mut rng);let dt=(0.001_f64.ln()+0.5*(rand(&mut rng)+1.)*(0.1_f64.ln()-0.001_f64.ln())).exp();
 w[l.dt.off+I+j]=dt+(-(-dt).exp_m1()).ln();w[l.skip+j]=1.;
 for k in 0..N{w[l.log_a+j*N+k]=((k+1)as f64).ln();}}
 Self{recipe,weights:w}
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let n=self.recipe.hours();let w=&self.weights;
 if x.len()!=self.recipe.track().width()||w.len()!=l.end||x.iter().chain(w).any(|v|!v.is_finite()){return Err("invalid Mamba input or weights".into())}
 let decay:[f64;S]=std::array::from_fn(|i|w[l.log_a+i].exp());if decay.iter().any(|v|!v.is_finite()||*v<=0.){return Err("invalid Mamba decay".into())}
 let mut t=Tape{stem:vec![0.;n*H],xz:vec![0.;n*2*I],conv:vec![0.;n*I],u:vec![0.;n*I],sel:vec![0.;n*(1+2*N)],raw_dt:vec![0.;n*I],dt:vec![0.;n*I],decay,state:vec![0.;(n+1)*S],a:vec![0.;n*S],y:vec![0.;n*I],gated:vec![0.;n*I],flat:vec![0.;n*H+4],point:[0.;24]};
 for i in 0..n{
 let p=i*H;let q=i*2*I;let j=i*I;let b=i*(1+2*N);
 l.stem.f(w,&x[i*V..(i+1)*V],&mut t.stem[p..p+H]);
 l.input.f(w,&t.stem[p..p+H],&mut t.xz[q..q+2*I]);
 for c in 0..I{let o=l.conv+c*(K+1);let mut z=w[o+K];for k in 0..K{if k<=i{z+=w[o+k]*t.xz[(i-k)*2*I+c];}}t.conv[j+c]=z;t.u[j+c]=silu(z);}
 l.select.f(w,&t.u[j..j+I],&mut t.sel[b..b+1+2*N]);
 l.dt.f(w,&t.sel[b..b+1],&mut t.raw_dt[j..j+I]);
 for c in 0..I{let dt=softplus(t.raw_dt[j+c]);if !dt.is_finite()||dt<=0.{return Err("invalid Mamba step".into())}t.dt[j+c]=dt;let u=t.u[j+c];let mut y=w[l.skip+c]*u;
 for k in 0..N{let m=c*N+k;if !(dt*t.decay[m]).is_finite(){return Err("nonfinite Mamba scaled pole".into())}
 let s=scan(t.state[i*S+m],dt,t.decay[m],t.sel[b+1+k],u);t.a[i*S+m]=s.a;t.state[(i+1)*S+m]=s.h;y+=t.sel[b+1+N+k]*s.h;}
 t.y[j+c]=y;t.gated[j+c]=y*silu(t.xz[q+I+c]);}
 l.out.f(w,&t.gated[j..j+I],&mut t.flat[p..p+H]);for h in 0..H{t.flat[p+h]+=t.stem[p+h];}
 }
 t.flat[n*H..].copy_from_slice(&x[n*V..]);l.head.f(w,&t.flat,&mut t.point);
 if t.stem.iter().chain(&t.xz).chain(&t.conv).chain(&t.u).chain(&t.sel).chain(&t.raw_dt).chain(&t.state).chain(&t.y).chain(&t.gated).chain(&t.flat).chain(&t.point).any(|v|!v.is_finite()){return Err("nonfinite Mamba forward".into())}Ok(t)
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{Ok(self.tape(x)?.point)}
 pub fn gradient(&self,x:&[f64],target:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let n=self.recipe.hours();let w=&self.weights;let t=self.tape(x)?;
 let mut loss=0.;let dy:[f64;24]=std::array::from_fn(|i|{let e=t.point[i]-target[i];loss+=e*e/24.;2.*e/24.});
 let mut g=vec![0.;l.end];let mut df=vec![0.;l.head.n];l.head.b(w,&mut g,&t.flat,&dy,&mut df);
 let mut adj=[0.;S];let mut dxz=vec![0.;n*2*I];
 for i in (0..n).rev(){
 let p=i*H;let q=i*2*I;let j=i*I;let b=i*(1+2*N);let mut dg=[0.;I];let mut du=[0.;I];let mut ds=[0.;1+2*N];let mut dd=[0.;I];let mut dstem=[0.;H];dstem.copy_from_slice(&df[p..p+H]);
 l.out.b(w,&mut g,&t.gated[j..j+I],&df[p..p+H],&mut dg);
 for c in 0..I{let gate=t.xz[q+I+c];let dy=dg[c]*silu(gate);dxz[q+I+c]+=dg[c]*t.y[j+c]*dsilu(gate);let u=t.u[j+c];let dt=t.dt[j+c];
 g[l.skip+c]+=dy*u;du[c]+=dy*w[l.skip+c];
 for k in 0..N{let m=c*N+k;let h=t.state[(i+1)*S+m];let cc=t.sel[b+1+N+k];ds[1+N+k]+=dy*h;
 let dh=adj[m]+dy*cc;let back=scan_backward(Scan{a:t.a[i*S+m],h},t.state[i*S+m],dt,t.decay[m],t.sel[b+1+k],u,dh);
 adj[m]=back[0];dd[c]+=back[1];g[l.log_a+m]+=back[2];ds[1+k]+=back[3];du[c]+=back[4];}
 dd[c]*=sigmoid(t.raw_dt[j+c]);}
 l.dt.b(w,&mut g,&t.sel[b..b+1],&dd,&mut ds[..1]);l.select.b(w,&mut g,&t.u[j..j+I],&ds,&mut du);
 for c in 0..I{let o=l.conv+c*(K+1);let dc=du[c]*dsilu(t.conv[j+c]);g[o+K]+=dc;for k in 0..K{if k<=i{let v=(i-k)*2*I+c;g[o+k]+=dc*t.xz[v];dxz[v]+=dc*w[o+k];}}}
 l.input.b(w,&mut g,&t.stem[p..p+H],&dxz[q..q+2*I],&mut dstem);let mut dx=[0.;V];l.stem.b(w,&mut g,&x[i*V..(i+1)*V],&dstem,&mut dx);
 }
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite Mamba gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{let(loss,g)=self.gradient(x,y)?;let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !norm.is_finite(){return Err("nonfinite gradient norm".into())}let s=if norm>5.{5./norm}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)}
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn scan_reference_and_selectivity(){
 let s=scan(0.4,0.2,1.5,-0.7,1.2);assert!((s.h-(0.4*(-0.3_f64).exp()-0.168)).abs()<1e-14);
 let p=scan(s.h,0.5,1.5,0.3,-0.8);let expected=(0.4*(-1.05_f64).exp()-0.168*(-0.75_f64).exp())-0.12;assert!((p.h-expected).abs()<1e-14);
 let fast=scan(1.,0.5,2.,0.,0.).h;let slow=scan(1.,0.05,2.,0.,0.).h;assert!(fast<slow);
 for r in [Recipe::MbB,Recipe::MbC]{let m=Mamba::new(r,42);assert_eq!(m.parameters(),if r==Recipe::MbB{7369}else{16585});let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let t=m.tape(&x).unwrap();let mut changed=x.clone();for v in &mut changed[10*V..]{*v+=0.5;}let u=m.tape(&changed).unwrap();assert_eq!(t.flat[..10*H],u.flat[..10*H]);assert_eq!(t.state[..11*S],u.state[..11*S]);assert_ne!(t.dt[..10*I],t.dt[10*I..20*I]);}
 }
 #[test]fn full_reference(){
 let r=Recipe::MbB;let l=Layout::new(r);let mut m=Mamba{recipe:r,weights:vec![0.;l.end]};let w=&mut m.weights;
 w[l.stem.off]=1.;w[l.input.off]=1.;w[l.input.off+I*H]=0.5;w[l.conv]=0.8;w[l.conv+1]=0.2;
 w[l.select.off]=0.4;w[l.select.off+I]=0.7;w[l.select.off+(1+N)*I]=-0.3;w[l.dt.off]=0.6;w[l.dt.off+I]=-1.;w[l.log_a]=2.0_f64.ln();w[l.skip]=0.2;w[l.out.off]=1.;w[l.head.off+H]=1.;
 let mut x=vec![0.;r.track().width()];x[0]=1.2;x[V]=-0.7;
 let sw=|x:f64|x/(1.+(-x).exp());let d=|u:f64|(1.+(0.24*u-1.).exp()).ln();let u0=sw(0.96);let u1=sw(-0.56+0.24);
 let h0=d(u0)*0.7*u0*u0;let h1=(-2.*d(u1)).exp()*h0+d(u1)*0.7*u1*u1;
 let expected=-0.7+(-0.3*u1*h1+0.2*u1)*sw(-0.35);
 assert!((m.forward(&x).unwrap()[0]-expected).abs()<1e-12);
 }
 #[test]fn gradient_and_learning(){
 for r in [Recipe::MbB,Recipe::MbC]{let mut m=Mamba::new(r,42);let l=Layout::new(r);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);let(initial,g)=m.gradient(&x,&y).unwrap();
 let mut ids:Vec<_>=(l.conv..l.out.off).collect();for a in [l.stem,l.input,l.out,l.head]{ids.extend([a.off,a.off+a.n*a.m-1,a.off+a.n*a.m,a.off+a.n*a.m+a.m-1]);}
 for i in ids{let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i} numeric={} analytic={}",(p-q)/2e-6,g[i]);}
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}
