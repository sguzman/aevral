//! Fixed-parameter exponential smoothing and linear Gaussian state-space models.
#[derive(Clone,Copy,Debug)]
pub enum Recipe { Ses(f64), Holt(f64,f64,f64), Level(f64), Trend(f64,f64) }
pub fn recipes()->Vec<(String,Recipe)>{
    let mut r=Vec::new();
    for a in [0.1,0.3,0.6,0.9]{r.push((format!("ses_a{a}"),Recipe::Ses(a)));}
    for a in [0.2,0.5]{for b in [0.05,0.2]{for phi in [0.8,1.0]{r.push((format!("holt_a{a}_b{b}_phi{phi}"),Recipe::Holt(a,b,phi)));}}}
    for q in [0.01,0.1,1.0,10.0]{r.push((format!("kalman_level_q{q}"),Recipe::Level(q)));}
    for q in [0.01,0.1]{for s in [0.0001,0.01,0.1]{r.push((format!("kalman_trend_q{q}_s{s}"),Recipe::Trend(q,s)));}}
    assert_eq!(r.len(),22);r
}
pub fn predict(recipe:Recipe,history:&[Option<f64>],h:usize)->Option<f64>{
    if ![1,3,6,12,24].contains(&h)||history.len()!=36||history.iter().flatten().any(|x|!x.is_finite()){return None;}
    let mut iter=history.iter().rev();
    let mut l=loop{match iter.next()?{Some(v)=>break *v,None=>continue}};
    let mut b=0.0;
    // Symmetric covariance matrix, initialized at unit variance.
    let(mut p00,mut p01,mut p11)=(1.0,0.0,1.0);
    for y in iter.copied().chain(std::iter::repeat(None).take(h+1)){
        match recipe{
            Recipe::Ses(a)=>{if let Some(y)=y{l+=a*(y-l);}}
            Recipe::Holt(a,beta,phi)=>{
                let old=l;let pred=l+phi*b;
                if let Some(y)=y{l=a*y+(1.0-a)*pred;b=beta*(l-old)+(1.0-beta)*phi*b;}
                else{l=pred;b*=phi;}
            }
            Recipe::Level(q)=>{
                p00+=q;
                if let Some(y)=y{
                    let k=p00/(p00+1.0);
                    l+=k*(y-l);
                    p00=(1.0-k).powi(2)*p00+k*k;
                }
            }
            Recipe::Trend(q,s)=>{
                l+=b;
                p00=p00+2.0*p01+p11+q;p01+=p11;p11+=s;
                if let Some(y)=y{
                    let k0=p00/(p00+1.0);let k1=p01/(p00+1.0);let e=y-l;
                    l+=k0*e;b+=k1*e;
                    let(a,c,d)=(p00,p01,p11);
                    // (I-KH) P (I-KH)' + K R K', R=1.
                    p00=(1.0-k0).powi(2)*a+k0*k0;
                    p01=(1.0-k0)*(c-k1*a)+k0*k1;
                    p11=d-2.0*k1*c+k1*k1*a+k1*k1;
                }
            }
        }
        if ![l,b,p00,p01,p11].iter().all(|x|x.is_finite()){return None;}
    }
    Some(l)
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn constant(){let h=[Some(0.3);36];for (_,r) in recipes(){for k in [1,3,6,12,24]{assert!((predict(r,&h,k).unwrap()-0.3).abs()<1e-12);}}}
    #[test]fn level_update(){
        let mut h=[None;36];h[1]=Some(0.0);h[0]=Some(1.0);
        assert!((predict(Recipe::Ses(0.3),&h,1).unwrap()-0.3).abs()<1e-12);
        assert!((predict(Recipe::Level(1.0),&h,1).unwrap()-2.0/3.0).abs()<1e-12);
    }
    #[test]fn holt_elapsed_gap(){
        let mut h=[None;36];h[2]=Some(0.0);h[1]=Some(1.0);
        assert!((predict(Recipe::Holt(1.0,1.0,1.0),&h,1).unwrap()-4.0).abs()<1e-12);
    }
    #[test]fn reject_invalid(){assert!(predict(Recipe::Ses(0.1),&[None;36],1).is_none());assert!(predict(Recipe::Level(1.0),&[Some(f64::NAN);36],1).is_none());}
}
