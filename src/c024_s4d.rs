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
