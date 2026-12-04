//! CPU diagonal complex state-space primitives for C024 S4D.
use std::ops::{Add,Sub,Mul,Div,Neg};
#[derive(Clone,Copy,Debug,Default,PartialEq)]
struct Z{r:f64,i:f64}
impl Z{
 fn new(r:f64,i:f64)->Self{Self{r,i}}
 fn real(r:f64)->Self{Self::new(r,0.)}
 fn conj(self)->Self{Self::new(self.r,-self.i)}
 fn abs(self)->f64{self.r.hypot(self.i)}
 fn finite(self)->bool{self.r.is_finite()&&self.i.is_finite()}
 fn exp(self)->Self{let e=self.r.exp();Self::new(e*self.i.cos(),e*self.i.sin())}
}
impl Add for Z{type Output=Self;fn add(self,b:Self)->Self{Self::new(self.r+b.r,self.i+b.i)}}
impl Sub for Z{type Output=Self;fn sub(self,b:Self)->Self{Self::new(self.r-b.r,self.i-b.i)}}
impl Neg for Z{type Output=Self;fn neg(self)->Self{Self::new(-self.r,-self.i)}}
impl Mul for Z{type Output=Self;fn mul(self,b:Self)->Self{Self::new(self.r*b.r-self.i*b.i,self.r*b.i+self.i*b.r)}}
impl Mul<f64> for Z{type Output=Self;fn mul(self,b:f64)->Self{Self::new(self.r*b,self.i*b)}}
impl Div for Z{type Output=Self;fn div(self,b:Self)->Self{
 // Scaled complex division avoids squaring large pole magnitudes.
 let s=b.r.abs().max(b.i.abs());let r=b.r/s;let i=b.i/s;let d=r*r+i*i;let x=self.r/s;let y=self.i/s;
 Self::new((x*r+y*i)/d,(y*r-x*i)/d)
}}
fn dot(a:Z,b:Z)->f64{a.r*b.r+a.i*b.i}
#[derive(Clone,Copy,Debug)]
struct Discrete{a:Z,b:Z,da:[Z;3],db:[Z;3]}
/// Derivatives ordered log(dt), log(decay), omega.
/// b = dt * phi_1(dt*A); near zero use the polynomial and its
/// exact derivative, avoiding cancellation in exp(z)-1 and db/dA.
fn discretize(log_dt:f64,log_decay:f64,omega:f64)->Result<Discrete,String>{
 let dt=log_dt.exp();let decay=log_decay.exp();
 if !(dt.is_finite()&&dt>0.&&decay.is_finite()&&decay>0.&&omega.is_finite()){return Err("invalid S4D pole or step".into())}
 let pole=Z::new(-decay,omega);let z=pole*dt;
 if !z.finite(){return Err("nonfinite S4D scaled pole".into())}
 let a=z.exp();let (b,db_dpole,db_dlogdt)=if z.abs()<1e-4{
 // expm1 through fifth order, divided by z analytically.
 let phi=Z::real(1.)+z*(Z::real(0.5)+z*(Z::real(1./6.)+z*(Z::real(1./24.)+z*(1./120.))));
 let dp=Z::real(0.5)+z*(Z::real(1./3.)+z*(Z::real(1./8.)+z*(1./30.)));
 (phi*dt,dp*dt*dt,(phi+z*dp)*dt)
 }else{
 let b=(a-Z::real(1.))/pole;
 (b,(a*dt-b)/pole,a*dt)
 };
 let dz=[z,Z::real(-decay*dt),Z::new(0.,dt)];
 let da=dz.map(|v|a*v);let db=[db_dlogdt,db_dpole*(-decay),db_dpole*Z::new(0.,1.)];
 if !a.finite()||!b.finite()||da.iter().chain(&db).any(|x|!x.finite()){return Err("nonfinite S4D discretization".into())}
 Ok(Discrete{a,b,da,db})
}
/// Reverse recurrence for loss gradient with real-coordinate adjoints.
/// bar_h is dL/d(real h), dL/d(imag h); multiplication adjoint uses conjugate.
fn recur_backward(d:Discrete,prev:Z,u:f64,bar_h:Z)->(Z,f64,[f64;3]){
 let bar_prev=d.a.conj()*bar_h;let bar_u=dot(bar_h,d.b);
 let g=std::array::from_fn(|j|dot(bar_h,d.da[j]*prev+d.db[j]*u));
 (bar_prev,bar_u,g)
}
#[cfg(test)]
mod spectral_tests{
 use super::*;
 fn near(a:Z,b:Z,tol:f64){assert!((a-b).abs()<tol,"{a:?} != {b:?}")}
 #[test]fn zoh_and_derivatives(){
 for p in [[-3.,-0.7,3.1],[-15.,-0.7,0.001],[-10.,-18.,0.],[-2.,1.,-5.]]{
 let d=discretize(p[0],p[1],p[2]).unwrap();assert!(d.a.abs()<=1.);
 for j in 0..3{let mut hi=p;let mut lo=p;hi[j]+=1e-5;lo[j]-=1e-5;let h=discretize(hi[0],hi[1],hi[2]).unwrap();let l=discretize(lo[0],lo[1],lo[2]).unwrap();near((h.a-l.a)*(0.5e5),d.da[j],1e-8);near((h.b-l.b)*(0.5e5),d.db[j],1e-8);}
 }
 let d=discretize(-20.,-20.,0.).unwrap();near(d.b,Z::real((-20_f64).exp()),1e-15);
 assert!(discretize(1000.,0.,0.).is_err());assert!(discretize(0.,-1000.,0.).is_err());
 }
 #[test]fn recurrence_matches_direct_convolution_and_adjoint(){
 let p=[-2.9,-0.6,4.2];let d=discretize(p[0],p[1],p[2]).unwrap();let u=[0.2,-1.1,0.7,0.3,1.2];let mut states=[Z::default();6];for t in 0..u.len(){states[t+1]=d.a*states[t]+d.b*u[t];let mut direct=Z::default();let mut k=d.b;for j in (0..=t).rev(){direct=direct+k*u[j];k=k*d.a;}near(states[t+1],direct,1e-13);}
 let target=Z::new(0.4,-0.3);let mut adj=states[5]-target;let mut g=[0.;3];let mut gu=[0.;5];
 for t in (0..5).rev(){let (prev,du,dg)=recur_backward(d,states[t],u[t],adj);adj=prev;gu[t]=du;for j in 0..3{g[j]+=dg[j];}}
 let loss=|p:[f64;3],u:[f64;5]|{let d=discretize(p[0],p[1],p[2]).unwrap();let mut h=Z::default();for v in u{h=d.a*h+d.b*v;}let e=h-target;0.5*dot(e,e)};
 for j in 0..3{let mut hi=p;let mut lo=p;hi[j]+=1e-6;lo[j]-=1e-6;assert!(((loss(hi,u)-loss(lo,u))/2e-6-g[j]).abs()<1e-8);}
 for j in 0..5{let mut hi=u;let mut lo=u;hi[j]+=1e-6;lo[j]-=1e-6;assert!(((loss(p,hi)-loss(p,lo))/2e-6-gu[j]).abs()<1e-8);}
 }
}

use crate::{adam::Adam,c024_features::Track};
const H:usize=4;const M:usize=4;const S:usize=H*M;const V:usize=10;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{SdB,SdC}
impl Recipe{
 pub fn track(self)->Track{match self{Self::SdB=>Track::B,Self::SdC=>Track::C}}
 fn hours(self)->usize{match self{Self::SdB=>72,Self::SdC=>168}}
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

struct Layout{stem:Aff,dt:usize,poles:usize,skip:usize,glu:Aff,head:Aff,end:usize}
impl Layout{
 fn new(r:Recipe)->Self{let mut o=0;let stem=Aff::alloc(&mut o,V,H);let dt=o;o+=H;let poles=o;o+=4*S;let skip=o;o+=H;let glu=Aff::alloc(&mut o,H,2*H);let head=Aff::alloc(&mut o,r.hours()*H+4,24);Self{stem,dt,poles,skip,glu,head,end:o}}
 fn mode(&self,m:usize)->usize{self.poles+4*m}
}
fn gelu(x:f64)->(f64,f64){
 let k=(2./std::f64::consts::PI).sqrt();let t=(k*(x+0.044715*x*x*x)).tanh();
 (0.5*x*(1.+t),0.5*(1.+t)+0.5*x*(1.-t*t)*k*(1.+3.*0.044715*x*x))
}
fn sigmoid(x:f64)->f64{if x>=0.{1./(1.+(-x).exp())}else{let e=x.exp();e/(1.+e)}}
#[derive(Clone)]
pub struct S4d{pub recipe:Recipe,pub weights:Vec<f64>}
struct Tape{d:[Discrete;S],c:[Z;S],state:Vec<Z>,u:Vec<f64>,z:Vec<f64>,act:Vec<f64>,glu:Vec<f64>,flat:Vec<f64>,point:[f64;24]}
impl S4d{
 pub fn new(recipe:Recipe,seed:u64)->Self{
 let l=Layout::new(recipe);let mut w=vec![0.;l.end];let mut rng=seed.max(1);
 l.stem.init(&mut w,&mut rng);
 for h in 0..H{w[l.dt+h]=0.001_f64.ln()+0.5*(rand(&mut rng)+1.)*(0.1_f64.ln()-0.001_f64.ln());w[l.skip+h]=1.;
 for m in 0..M{let o=l.mode(h*M+m);w[o]=0.5_f64.ln();w[o+1]=std::f64::consts::PI*m as f64;w[o+2]=rand(&mut rng)*(3.0_f64/4.).sqrt();w[o+3]=rand(&mut rng)*(3.0_f64/4.).sqrt();}}
 l.glu.init(&mut w,&mut rng);l.head.init(&mut w,&mut rng);Self{recipe,weights:w}
 }

 pub fn save(&self)->Result<Vec<u8>,String>{
 let l=Layout::new(self.recipe);
 if self.weights.len()!=l.end||self.weights.iter().any(|v|!v.is_finite()){return Err("invalid S4D weights".into())}
 for m in 0..S{let o=l.mode(m);discretize(self.weights[l.dt+m/M],self.weights[o],self.weights[o+1])?;}
 let mut b=b"AEVC024S4D-model\x01".to_vec();b.push(match self.recipe{Recipe::SdB=>0,Recipe::SdC=>1});for v in &self.weights{b.extend(v.to_le_bytes());}Ok(b)
 }
 pub fn load(bytes:&[u8],recipe:Recipe)->Result<Self,String>{
 let b=bytes.strip_prefix(b"AEVC024S4D-model\x01").ok_or("bad S4D magic")?;let l=Layout::new(recipe);let tag=match recipe{Recipe::SdB=>0,Recipe::SdC=>1};
 if b.len()!=1+8*l.end||b[0]!=tag{return Err("S4D recipe or length mismatch".into())}
 let weights:Vec<_>=b[1..].chunks_exact(8).map(|c|f64::from_le_bytes(c.try_into().unwrap())).collect();let m=Self{recipe,weights};m.save()?;Ok(m)
 }
 pub fn parameters(&self)->usize{self.weights.len()}
 fn tape(&self,x:&[f64])->Result<Tape,String>{
 let l=Layout::new(self.recipe);let n=self.recipe.hours();let w=&self.weights;
 if x.len()!=self.recipe.track().width()||w.len()!=l.end||x.iter().chain(w).any(|v|!v.is_finite()){return Err("invalid S4D input or weights".into())}
 let mut d=Vec::with_capacity(S);let mut c=[Z::default();S];
 for m in 0..S{let o=l.mode(m);d.push(discretize(w[l.dt+m/M],w[o],w[o+1])?);c[m]=Z::new(w[o+2],w[o+3]);}
 let d:[Discrete;S]=d.try_into().map_err(|_|"invalid S4D mode count")?;
 let mut state=vec![Z::default();(n+1)*S];let mut u=vec![0.;n*H];let mut z=vec![0.;n*H];let mut act=vec![0.;n*H];let mut glu=vec![0.;n*2*H];let mut flat=vec![0.;n*H+4];
 for t in 0..n{let j=t*H;let k=t*2*H;l.stem.f(w,&x[t*V..(t+1)*V],&mut u[j..j+H]);
 for h in 0..H{let mut y=w[l.skip+h]*u[j+h];for m in h*M..(h+1)*M{let next=d[m].a*state[t*S+m]+d[m].b*u[j+h];state[(t+1)*S+m]=next;y+=2.*(c[m]*next).r;}z[j+h]=y;act[j+h]=gelu(y).0;}
 l.glu.f(w,&act[j..j+H],&mut glu[k..k+2*H]);for h in 0..H{flat[j+h]=u[j+h]+glu[k+h]*sigmoid(glu[k+H+h]);}}
 flat[n*H..].copy_from_slice(&x[n*V..]);let mut point=[0.;24];l.head.f(w,&flat,&mut point);
 if state.iter().any(|v|!v.finite())||u.iter().chain(&z).chain(&act).chain(&glu).chain(&flat).chain(&point).any(|v|!v.is_finite()){return Err("nonfinite S4D forward".into())}
 Ok(Tape{d,c,state,u,z,act,glu,flat,point})
 }
 pub fn forward(&self,x:&[f64])->Result<[f64;24],String>{Ok(self.tape(x)?.point)}
 pub fn gradient(&self,x:&[f64],y:&[f64;24])->Result<(f64,Vec<f64>),String>{
 let l=Layout::new(self.recipe);let n=self.recipe.hours();let w=&self.weights;let t=self.tape(x)?;
 let mut loss=0.;let dy:[f64;24]=std::array::from_fn(|i|{let e=t.point[i]-y[i];loss+=e*e/24.;2.*e/24.});
 let mut g=vec![0.;l.end];let mut df=vec![0.;l.head.n];l.head.b(w,&mut g,&t.flat,&dy,&mut df);
 let mut adj=[Z::default();S];
 for i in (0..n).rev(){let j=i*H;let k=i*2*H;let mut dg=[0.;2*H];let mut du=[0.;H];let mut da=[0.;H];
 for h in 0..H{let gate=sigmoid(t.glu[k+H+h]);let d=df[j+h];du[h]=d;dg[h]=d*gate;dg[H+h]=d*t.glu[k+h]*gate*(1.-gate);}
 l.glu.b(w,&mut g,&t.act[j..j+H],&dg,&mut da);
 for h in 0..H{let dz=da[h]*gelu(t.z[j+h]).1;g[l.skip+h]+=dz*t.u[j+h];du[h]+=dz*w[l.skip+h];
 for m in h*M..(h+1)*M{let o=l.mode(m);let state=t.state[(i+1)*S+m];g[o+2]+=2.*dz*state.r;g[o+3]-=2.*dz*state.i;let bh=adj[m]+t.c[m].conj()*(2.*dz);
 let(prev,bu,dp)=recur_backward(t.d[m],t.state[i*S+m],t.u[j+h],bh);adj[m]=prev;du[h]+=bu;g[l.dt+h]+=dp[0];g[o]+=dp[1];g[o+1]+=dp[2];}}
 let mut dx=[0.;V];l.stem.b(w,&mut g,&x[i*V..(i+1)*V],&du,&mut dx);}
 if !loss.is_finite()||g.iter().any(|v|!v.is_finite()){return Err("nonfinite S4D gradient".into())}Ok((loss,g))
 }
 pub fn step(&mut self,x:&[f64],y:&[f64;24],opt:&mut Adam)->Result<f64,String>{
 let(loss,g)=self.gradient(x,y)?;let norm=g.iter().fold(0.0_f64,|a,&v|a.hypot(v));if !norm.is_finite(){return Err("nonfinite gradient norm".into())}
 let s=if norm>5.{5./norm}else{1.};opt.begin();for(w,d)in self.weights.iter_mut().zip(g){opt.update(w,d*s);}opt.finish();Ok(loss)
 }
}
#[cfg(test)]
mod model_tests{
 use super::*;
 #[test]fn nonzero_reference_and_counts(){
 for r in [Recipe::SdB,Recipe::SdC]{let l=Layout::new(r);assert_eq!(l.end,if r==Recipe::SdB{7188}else{16404});let mut model=S4d{recipe:r,weights:vec![0.;l.end]};
 let mut x=vec![0.;r.track().width()];x[0]=1.2;x[V]=-0.7;
 let w=&mut model.weights;w[l.stem.off]=1.;w[l.dt]=0.1_f64.ln();w[l.mode(0)]=0.5_f64.ln();w[l.mode(0)+1]=2.;w[l.mode(0)+2]=0.8;w[l.mode(0)+3]=-0.4;w[l.skip]=0.3;
 w[l.glu.off]=1.;w[l.head.off+H]=1.;w[l.head.off+r.hours()*H]=0.4;x[r.hours()*V]=0.5;
 let response=|t:f64|{let e=(-0.5*t).exp();let(c,s)=((2.*t).cos(),(2.*t).sin());((e*(-0.5*c+2.*s)+0.5)/4.25,(e*(-0.5*s-2.*c)+2.)/4.25)};
 let (r1,i1)=response(0.1);let (r2,i2)=response(0.2);
 let hr=1.2*(r2-r1)-0.7*r1;let hi=1.2*(i2-i1)-0.7*i1;let z=2.*(0.8*hr+0.4*hi)-0.21;
 let a=0.5*z*(1.+((2./std::f64::consts::PI).sqrt()*(z+0.044715*z.powi(3))).tanh());let expected=-0.7+0.5*a+0.2;
 let pred=model.forward(&x).unwrap();assert!((pred[0]-expected).abs()<1e-12,"{pred:?} {expected}");assert!(pred[1..].iter().all(|&v|v==0.));
 }}
 #[test]fn full_gradient_and_learning(){
 for r in [Recipe::SdB,Recipe::SdC]{let mut m=S4d::new(r,42);let l=Layout::new(r);
 let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();let y=std::array::from_fn(|i|i as f64/24.-0.5);
 let(initial,g)=m.gradient(&x,&y).unwrap();let mut ids:Vec<_>=(l.dt..l.glu.off).collect();
 for a in [l.stem,l.glu,l.head]{ids.extend([a.off,a.off+a.n*a.m-1,a.off+a.n*a.m,a.off+a.n*a.m+a.m-1]);}
 for i in ids{let old=m.weights[i];m.weights[i]=old+1e-6;let p=m.gradient(&x,&y).unwrap().0;m.weights[i]=old-1e-6;let q=m.gradient(&x,&y).unwrap().0;m.weights[i]=old;assert!(((p-q)/2e-6-g[i]).abs()<4e-6,"{r:?} {i} numeric={} analytic={}",(p-q)/2e-6,g[i]);}
 let mut opt=Adam::new(m.parameters(),0.001);for _ in 0..150{m.step(&x,&y,&mut opt).unwrap();}assert!(m.gradient(&x,&y).unwrap().0<initial*0.05);
 }}
}

#[cfg(test)]
#[test]fn strict_s4d_persistence(){
 for r in [Recipe::SdB,Recipe::SdC]{
 let m=S4d::new(r,42);let x:Vec<_>=(0..r.track().width()).map(|i|((i*17)%97)as f64/48.-1.).collect();
 let b=m.save().unwrap();let z=S4d::load(&b,r).unwrap();assert_eq!(m.forward(&x).unwrap(),z.forward(&x).unwrap());assert_eq!(b,z.save().unwrap());
 assert!(S4d::load(&b[..b.len()-1],r).is_err());let other=if r==Recipe::SdB{Recipe::SdC}else{Recipe::SdB};assert!(S4d::load(&b,other).is_err());
 let mut bad=b.clone();let n=bad.len();bad[n-8..].copy_from_slice(&f64::NAN.to_le_bytes());assert!(S4d::load(&bad,r).is_err());
 let mut invalid=m.clone();invalid.weights[Layout::new(r).dt]=1000.;assert!(invalid.save().is_err());
 }}

use crate::c024_model::{Input,TrainRow,TargetScale,FitConfig,ModelAdapter,Forecast,valid_input};
use std::time::{Duration,Instant};
pub struct S4dAdapter{model:S4d,cutoff:i64,scale:TargetScale}
impl S4dAdapter{
 pub fn fit(recipe:Recipe,cutoff:i64,scale:TargetScale,rows:&[TrainRow],cfg:FitConfig)->Result<Self,String>{
  if ![42,123].contains(&cfg.seed)||cfg.epochs==0||cfg.epochs>12||cfg.time_limit.is_zero()||cfg.time_limit>Duration::from_secs(1800)||rows.is_empty()||rows.len()>8192||cutoff%60!=0||cutoff<=0||cutoff>=crate::weather::minute_limit()||rows.windows(2).any(|w|w[0].input.origin>=w[1].input.origin){return Err("invalid S4d fit contract".into())}
  let deadline=Instant::now()+cfg.time_limit;
  for r in rows{valid_input(recipe.track(),&r.input)?;if r.input.origin+1440>=cutoff||r.target.iter().any(|v|!v.is_finite()){return Err("invalid S4d training row or cutoff".into())}}
  let mut model=S4d::new(recipe,cfg.seed);let mut opt=crate::adam::Adam::new(model.parameters(),0.001);
  let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=cfg.seed;
  for _ in 0..cfg.epochs{
   for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
   for &i in &order{if Instant::now()>=deadline{return Err("S4d fit deadline".into())}let r=&rows[i];model.step(&r.input.values,&r.target,&mut opt)?;}
  }
  if Instant::now()>=deadline{return Err("S4d fit deadline".into())}
  model.save()?;Ok(Self{model,cutoff,scale})
 }
 pub fn load(bytes:&[u8],recipe:Recipe,cutoff:i64,scale:TargetScale)->Result<Self,String>{
  let b=bytes.strip_prefix(b"AEVC024S4D-adapter\x01").ok_or("bad S4d adapter magic")?;
  if b.len()<24||cutoff<=0||cutoff%60!=0||cutoff>=crate::weather::minute_limit(){return Err("invalid S4d adapter header".into())}
  let (mean,sd)=scale.values();
  if b[..8]!=cutoff.to_le_bytes()||b[8..16]!=mean.to_le_bytes()||b[16..24]!=sd.to_le_bytes(){return Err("S4d metadata mismatch".into())}
  Ok(Self{model:S4d::load(&b[24..],recipe)?,cutoff,scale})
 }
}
impl ModelAdapter for S4dAdapter{
 fn track(&self)->Track{self.model.recipe.track()}
 fn parameters(&self)->usize{self.model.parameters()}
 fn predict(&self,input:&Input)->Result<Forecast,String>{
  valid_input(self.track(),input)?;if input.origin+60<self.cutoff{return Err("prediction before cutoff".into())}
  let(mean,sd)=self.scale.values();let point=self.model.forward(&input.values)?.map(|v|v*sd+mean);
  let f=Forecast{point,support:None};f.validate()?;Ok(f)
 }
 fn save(&self)->Result<Vec<u8>,String>{
  let mut b=b"AEVC024S4D-adapter\x01".to_vec();let(mean,sd)=self.scale.values();
  b.extend(self.cutoff.to_le_bytes());b.extend(mean.to_le_bytes());b.extend(sd.to_le_bytes());b.extend(self.model.save()?);Ok(b)
 }
}
#[cfg(test)]
#[test]fn adapter_contract(){
 let cutoff=6000;let scale=TargetScale::new(10.,2.).unwrap();
 for r in [Recipe::SdB,Recipe::SdC]{
  let rows:Vec<_>=(0..8).map(|i|TrainRow{input:Input{origin:i*60,values:vec![0.1;r.track().width()]},target:[0.2;24]}).collect();
  let cfg=FitConfig{seed:42,epochs:2,time_limit:Duration::from_secs(30)};
  let m=S4dAdapter::fit(r,cutoff,scale,&rows,cfg).unwrap();let b=m.save().unwrap();
  let z=S4dAdapter::load(&b,r,cutoff,scale).unwrap();
  let x=Input{origin:cutoff-60,values:vec![0.1;r.track().width()]};
  assert_eq!(m.predict(&x).unwrap().point,z.predict(&x).unwrap().point);assert_eq!(b,z.save().unwrap());
  assert!(S4dAdapter::load(&b,r,cutoff+60,scale).is_err());
  assert!(S4dAdapter::fit(r,1440,scale,&rows,cfg).is_err());
  assert!(m.predict(&Input{origin:cutoff-120,values:x.values}).is_err());
 }
}
