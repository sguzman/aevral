//! Deterministic sparse elastic-net and source-size-weighted L1.
use std::collections::BTreeMap;
#[derive(Debug)]pub struct SparseModel{pub intercept:f64,pub weights:Vec<f64>,pub residual:f64,pub sweeps:usize,pub objective:f64}
pub fn source_weights(names:&[String])->Vec<f64>{
    let src=|s:&str|s.split_once("__").map(|(a,_)|a.to_owned()).unwrap_or_else(||"own_cpi_lags".into());
    let mut counts=BTreeMap::new();for s in names{*counts.entry(src(s)).or_insert(0usize)+=1;}
    names.iter().map(|s|(counts[&src(s)] as f64).sqrt()).collect()
}
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn shrink(v:f64,t:f64)->f64{v.signum()*(v.abs()-t).max(0.)}
pub fn fit(z:&[Vec<f64>],y:&[f64],l1:f64,l2:f64,weights:&[f64],max_sweeps:usize)->Result<SparseModel,String>{
    let n=z.len();let p=weights.len();if n==0||p==0||y.len()!=n||z.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite()))||y.iter().any(|v|!v.is_finite())||!l1.is_finite()||!l2.is_finite()||l1<=0.||l2<0.||weights.iter().any(|w|!w.is_finite()||*w<=0.){return Err("invalid shape or penalty".into());}
    let nf=n as f64;let intercept=y.iter().sum::<f64>()/nf;let yc=y.iter().map(|v|v-intercept).collect::<Vec<_>>();
    let cols=(0..p).map(|j|z.iter().map(|r|r[j]).collect::<Vec<_>>()).collect::<Vec<_>>();
    let denom=cols.iter().map(|c|dot(c,c)/nf+l2).collect::<Vec<_>>();if denom.iter().any(|d|*d<=0.||!d.is_finite()){return Err("invalid column curvature".into());}
    let scale=cols.iter().map(|c|(dot(c,&yc)/nf).abs()).fold(0.0f64,f64::max);let tol=1e-7*(1.+scale);
    let mut w=vec![0.;p];let mut r=yc.clone();let mut kkt=f64::INFINITY;
    for sweep in 1..=max_sweeps{
        for j in 0..p{
            let col=&cols[j];let rho=dot(col,&r)/nf+(denom[j]-l2)*w[j];
            let new=shrink(rho,l1*weights[j])/denom[j];let change=new-w[j];
            if change!=0.{for i in 0..n{r[i]-=col[i]*change;}w[j]=new;}
        }
        if sweep%10==0||sweep==1||sweep==max_sweeps{
            for i in 0..n{r[i]=yc[i]-dot(&z[i],&w);}
            kkt=0.;for j in 0..p{
                let g=-dot(&cols[j],&r)/nf+l2*w[j];
                let err=if w[j]==0.{(g.abs()-l1*weights[j]).max(0.)}else{(g+l1*weights[j]*w[j].signum()).abs()};
                if !err.is_finite(){return Err("nonfinite KKT".into());}kkt=kkt.max(err);
            }
            if kkt<=tol{
                let objective=dot(&r,&r)/(2.*nf)+l1*w.iter().zip(weights).map(|(a,b)|a.abs()*b).sum::<f64>()+l2*dot(&w,&w)/2.;
                if !objective.is_finite(){return Err("nonfinite objective".into());}
                return Ok(SparseModel{intercept,weights:w,residual:kkt,sweeps:sweep,objective});
            }
        }
    }
    Err(format!("nonconvergence sweeps={max_sweeps} KKT={kkt} tolerance={tol}"))
}
impl SparseModel{pub fn predict(&self,z:&[f64])->f64{assert_eq!(z.len(),self.weights.len());self.intercept+dot(z,&self.weights)}}
#[cfg(test)]mod tests{use super::*;
#[test]fn analytic_soft_threshold(){let z=vec![vec![-1.],vec![1.]];let y=[0.,4.];let m=fit(&z,&y,0.5,0.5,&[1.],3000).unwrap();assert!((m.weights[0]-1.).abs()<1e-10);assert!((m.predict(&[2.])-4.).abs()<1e-10);}
#[test]fn zero_solution(){let z=vec![vec![-1.],vec![1.]];let m=fit(&z,&[0.,2.],2.,0.,&[1.],3000).unwrap();assert_eq!(m.weights,vec![0.]);}
#[test]fn weight_groups(){let n=["A__x","A__y","B__x","lag2","lag3"].iter().map(|x|x.to_string()).collect::<Vec<_>>();assert_eq!(source_weights(&n),vec![2f64.sqrt(),2f64.sqrt(),1.,2f64.sqrt(),2f64.sqrt()]);}
#[test]fn exhaustion_is_failure(){assert!(fit(&[vec![-1.],vec![1.]],&[0.,4.],0.1,0.,&[1.],0).is_err());}}
