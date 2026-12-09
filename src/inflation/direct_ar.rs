//! Direct AR ridge regression on standardized, train-only lag features.
#[derive(Debug)]
pub struct Model { pub means:Vec<f64>,pub scales:Vec<f64>,pub weights:Vec<f64>,pub intercept:f64 }
pub fn fit(xs:&[Vec<Option<f64>>],ys:&[f64],p:usize,lambda:f64)->Result<Model,String>{
    if xs.len()!=ys.len()||xs.len()<=p||p==0||!lambda.is_finite()||lambda<0.0{return Err("invalid training shape/penalty".into());}
    let n=xs.len() as f64;
    let mut means=vec![];let mut scales=vec![];
    for j in 0..p {
        let vals=xs.iter().filter_map(|x|x.get(j).copied().flatten()).collect::<Vec<_>>();
        if vals.is_empty()||vals.iter().any(|v|!v.is_finite()){return Err("missing or nonfinite column".into());}
        let mu=vals.iter().sum::<f64>()/vals.len() as f64;
        let sd=(vals.iter().map(|v|(v-mu).powi(2)).sum::<f64>()/n).sqrt();
        means.push(mu);scales.push(if sd>1e-12{sd}else{1.0});
    }
    if ys.iter().any(|v|!v.is_finite()){return Err("nonfinite target".into());}
    let intercept=ys.iter().sum::<f64>()/n;
    let mut a=vec![vec![0.0;p+1];p];
    for (x,y) in xs.iter().zip(ys) {
        if x.len()<p{return Err("short row".into());}
        let z=(0..p).map(|j|(x[j].unwrap_or(means[j])-means[j])/scales[j]).collect::<Vec<_>>();
        for j in 0..p {
            for k in 0..p{a[j][k]+=z[j]*z[k]/n;}
            a[j][p]+=z[j]*(y-intercept)/n;
        }
    }
    for j in 0..p{a[j][j]+=lambda;}
    for j in 0..p{
        let pivot=(j..p).max_by(|&u,&v|a[u][j].abs().total_cmp(&a[v][j].abs())).unwrap();
        if !a[pivot][j].is_finite()||a[pivot][j].abs()<1e-12{return Err("rank deficient".into());}
        a.swap(j,pivot);let d=a[j][j];for k in j..=p{a[j][k]/=d;}
        for i in 0..p{if i!=j{let f=a[i][j];for k in j..=p{let v=a[j][k];a[i][k]-=f*v;}}}
    }
    let weights=a.iter().map(|r|r[p]).collect::<Vec<_>>();
    if weights.iter().any(|w|!w.is_finite()){return Err("nonfinite coefficient".into());}
    Ok(Model{means,scales,weights,intercept})
}
impl Model{
    pub fn predict(&self,x:&[Option<f64>])->f64 {
        self.intercept+self.weights.iter().enumerate().map(|(j,w)|w*(x[j].unwrap_or(self.means[j])-self.means[j])/self.scales[j]).sum::<f64>()
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn exact_linear(){
        let x=(0..20).map(|i|vec![Some(i as f64)]).collect::<Vec<_>>();
        let y=(0..20).map(|i|2.0+3.0*i as f64).collect::<Vec<_>>();
        let m=fit(&x,&y,1,0.0).unwrap();assert!((m.predict(&[Some(21.0)])-65.0).abs()<1e-9);
        assert!((m.predict(&[None])-30.5).abs()<1e-9);
    }
    #[test]fn penalty_shrinks(){
        let x=(0..20).map(|i|vec![Some(i as f64)]).collect::<Vec<_>>();
        let y=(0..20).map(|i|i as f64).collect::<Vec<_>>();
        let a=fit(&x,&y,1,0.0).unwrap();let b=fit(&x,&y,1,1.0).unwrap();
        assert!((b.weights[0]-a.weights[0]/2.0).abs()<1e-9);
    }
    #[test]fn missing_and_singular(){
        let x=vec![vec![Some(1.0),Some(1.0)],vec![Some(2.0),Some(2.0)],vec![None,None],vec![Some(3.0),Some(3.0)]];
        let y=[1.0,2.0,2.0,3.0];assert!(fit(&x,&y,2,0.0).is_err());let m=fit(&x,&y,2,0.1).unwrap();assert!((m.means[0]-2.0).abs()<1e-12);assert!((m.predict(&[None,None])-2.0).abs()<1e-12);
    }
}
