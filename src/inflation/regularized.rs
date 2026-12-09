//! Fold-only preprocessing and positive-penalty primal/dual ridge.
use std::collections::BTreeSet;
#[derive(Clone,Debug)]
pub struct Column {pub index:usize,pub name:String,pub mean:f64,pub scale:f64,pub finite:usize}
#[derive(Debug)]
pub struct Prepared {pub columns:Vec<Column>,pub decisions:Vec<(String,String,usize)>,pub z:Vec<Vec<f64>>}
pub fn prepare(x:&[Vec<Option<f64>>],names:&[String],indices:&[usize])->Result<Prepared,String>{
    let n=x.len();if n<24||x.iter().any(|r|r.len()!=names.len()){return Err("shape".into());}
    let mut order=indices.to_vec();order.sort_by(|a,b|names[*a].cmp(&names[*b]));
    let mut seen=BTreeSet::new();let mut columns=vec![];let mut decisions=vec![];
    for j in order {
        let vals=x.iter().filter_map(|r|r[j]).collect::<Vec<_>>();
        let k=vals.len();
        if vals.iter().any(|v|!v.is_finite()){return Err("nonfinite feature".into());}
        if k<24||k*4<n{decisions.push((names[j].clone(),"coverage".into(),k));continue;}
        let mean=vals.iter().sum::<f64>()/k as f64;
        let scale=(vals.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/n as f64).sqrt();
        if !scale.is_finite(){return Err("invalid scale".into());}
        if scale<=1e-12{decisions.push((names[j].clone(),"constant".into(),k));continue;}
        let key=x.iter().map(|r|r[j].map(|v|if v==0.0{0}else{v.to_bits()})).collect::<Vec<_>>();
        if !seen.insert(key){decisions.push((names[j].clone(),"duplicate".into(),k));continue;}
        decisions.push((names[j].clone(),"kept".into(),k));
        columns.push(Column{index:j,name:names[j].clone(),mean,scale,finite:k});
    }
    let z=x.iter().map(|r|transform(r,&columns)).collect();
    Ok(Prepared{columns,decisions,z})
}
pub fn transform(x:&[Option<f64>],columns:&[Column])->Vec<f64>{
    columns.iter().map(|c|x[c.index].map(|v|(v-c.mean)/c.scale).unwrap_or(0.0)).collect()
}
fn dot(a:&[f64],b:&[f64])->f64{a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn cholesky(mut a:Vec<Vec<f64>>,b:&[f64])->Result<Vec<f64>,String>{
    let n=a.len();if b.len()!=n{return Err("rhs shape".into());}
    for i in 0..n{
        for j in 0..=i{
            let v=a[i][j]-(0..j).map(|k|a[i][k]*a[j][k]).sum::<f64>();
            if i==j{if !(v>0.0&&v.is_finite()){return Err("not SPD".into());}a[i][j]=v.sqrt();}
            else{a[i][j]=v/a[j][j];}
        }
    }
    let mut x=b.to_vec();
    for i in 0..n{x[i]=(x[i]-(0..i).map(|j|a[i][j]*x[j]).sum::<f64>())/a[i][i];}
    for i in (0..n).rev(){x[i]=(x[i]-(i+1..n).map(|j|a[j][i]*x[j]).sum::<f64>())/a[i][i];}
    if x.iter().any(|v|!v.is_finite()){return Err("nonfinite solution".into());}Ok(x)
}
pub struct RidgeSystem<'a>{z:&'a[Vec<f64>],centered:Vec<f64>,pub intercept:f64,gram:Vec<Vec<f64>>,rhs:Vec<f64>,pub dual:bool}
#[derive(Debug)]pub struct RidgeModel{pub intercept:f64,pub weights:Vec<f64>,pub residual:f64}
impl<'a> RidgeSystem<'a>{
    pub fn new(z:&'a[Vec<f64>],y:&[f64])->Result<Self,String>{
        let n=z.len();if n==0||n!=y.len()||y.iter().any(|v|!v.is_finite()){return Err("shape or target".into());}
        let p=z[0].len();if p==0||z.iter().any(|r|r.len()!=p||r.iter().any(|v|!v.is_finite())){return Err("feature shape".into());}
        let intercept=y.iter().sum::<f64>()/n as f64;let centered=y.iter().map(|v|v-intercept).collect::<Vec<_>>();
        let dual=p>n;let m=if dual{n}else{p};let mut gram=vec![vec![0.;m];m];
        for i in 0..m{for j in 0..=i{let v=if dual{dot(&z[i],&z[j])}else{z.iter().map(|r|r[i]*r[j]).sum()};gram[i][j]=v;gram[j][i]=v;}}
        let rhs=if dual{centered.clone()}else{(0..p).map(|j|z.iter().zip(&centered).map(|(r,y)|r[j]*y).sum()).collect()};
        Ok(Self{z,centered,intercept,gram,rhs,dual})
    }
    pub fn fit(&self,lambda:f64)->Result<RidgeModel,String>{
        if !lambda.is_finite()||lambda<=0.0{return Err("nonpositive penalty".into());}
        let n=self.z.len();let p=self.z[0].len();let mut a=self.gram.clone();
        for i in 0..a.len(){a[i][i]+=n as f64*lambda;}
        let x=cholesky(a,&self.rhs)?;
        let weights=if self.dual{(0..p).map(|j|self.z.iter().zip(&x).map(|(r,v)|r[j]*v).sum::<f64>()).collect()}else{x};
        let e=self.z.iter().zip(&self.centered).map(|(r,y)|dot(r,&weights)-y).collect::<Vec<_>>();
        let(mut residual,mut scale)=(0.0f64,0.0f64);
        for j in 0..p{
            let g=self.z.iter().zip(&e).map(|(r,v)|r[j]*v).sum::<f64>()/n as f64+lambda*weights[j];
            let target=self.z.iter().zip(&self.centered).map(|(r,v)|r[j]*v).sum::<f64>()/n as f64;
            residual=residual.max(g.abs());scale=scale.max(target.abs());
        }
        if !residual.is_finite()||residual>1e-8*(1.0+scale){return Err(format!("KKT residual {residual}"));}
        Ok(RidgeModel{intercept:self.intercept,weights,residual})
    }
}
impl RidgeModel{pub fn predict(&self,z:&[f64])->f64{assert_eq!(z.len(),self.weights.len());self.intercept+dot(z,&self.weights)}}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn primal_analytic(){let z=vec![vec![-1.],vec![1.]];let y=[0.,4.];let s=RidgeSystem::new(&z,&y).unwrap();assert!(!s.dual);let m=s.fit(1.).unwrap();assert!((m.weights[0]-1.).abs()<1e-12);assert!((m.predict(&[2.])-4.).abs()<1e-12);}
    #[test]fn dual_analytic(){let z=vec![vec![-1.,-1.,-1.],vec![1.,1.,1.]];let s=RidgeSystem::new(&z,&[0.,4.]).unwrap();assert!(s.dual);let m=s.fit(1.).unwrap();for w in m.weights{assert!((w-0.5).abs()<1e-12);}}
    #[test]fn fold_only_lexical_missing(){let x=(0..30).map(|i|vec![Some(i as f64),Some(i as f64),Some(1.),if i<24{Some(i as f64)}else{None},None]).collect::<Vec<_>>();let names=["z","a","constant","masked","empty"].iter().map(|s|s.to_string()).collect::<Vec<_>>();let p=prepare(&x,&names,&[0,1,2,3,4]).unwrap();assert_eq!(p.columns.iter().map(|c|c.name.as_str()).collect::<Vec<_>>(),vec!["a","masked"]);assert_eq!(transform(&[None;5],&p.columns),vec![0.,0.]);let mut future=x.clone();future.push(vec![Some(999.);5]);let q=prepare(&future[..30],&names,&[0,1,2,3,4]).unwrap();assert_eq!(p.z,q.z);}
    #[test]fn rejects_invalid_penalty(){let z=vec![vec![-1.],vec![1.]];assert!(RidgeSystem::new(&z,&[0.,1.]).unwrap().fit(0.).is_err());}
}
