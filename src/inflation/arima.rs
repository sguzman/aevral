//! Bounded conditional least squares ARIMA, fixed fold parameters.
#[derive(Clone,Copy,Debug)]
pub struct Order(pub usize,pub usize,pub usize);
pub const ORDERS:[Order;8]=[Order(1,0,0),Order(2,0,0),Order(0,0,1),Order(1,0,1),Order(0,1,0),Order(0,1,1),Order(1,1,0),Order(1,1,1)];
#[derive(Clone,Debug)]
pub struct Model{pub order:Order,pub center:f64,pub params:Vec<f64>,pub sse:f64,pub n:usize,pub evals:usize}
fn filter(m:&Model,y:&[Option<f64>],steps:usize)->Option<(f64,f64,usize)>{
    let Order(p,d,q)=m.order;
    let phi1=if p==0{0.0}else if p==2{m.params[0]*(1.0-m.params[1])}else{m.params[0]};
    let phi2=if p==2{m.params[1]}else{0.0};
    let theta=if q==1{m.params[p]}else{0.0};
    let mut it=y.iter().copied();
    let mut level=loop{if let Some(v)=it.next()?{break v}};
    let(mut z1,mut z2,mut e)=(if d==0{level-m.center}else{0.0},0.0,0.0);
    let(mut sse,mut n)=(0.0,0usize);
    for (i,obs) in it.chain(std::iter::repeat(None).take(steps)).enumerate(){
        let zhat=phi1*z1+phi2*z2+theta*e;
        let vhat=if d==1{level+m.center+zhat}else{m.center+zhat};
        let v=obs.unwrap_or(vhat);
        e=if obs.is_some(){v-vhat}else{0.0};
        let z=if d==1{v-level-m.center}else{v-m.center};
        if i>=12&&obs.is_some(){sse+=e*e;n+=1;}
        level=v;z2=z1;z1=z;
        if ![level,z1,z2,e,sse].iter().all(|v|v.is_finite()){return None;}
    }
    Some((level,sse,n))
}
pub fn fit(order:Order,y:&[Option<f64>])->Option<Model>{
    let Order(p,d,q)=order;
    if y.len()<36||y.iter().flatten().any(|x|!x.is_finite()){return None;}
    let vals=if d==0{y.iter().flatten().copied().collect::<Vec<_>>()}else{y.windows(2).filter_map(|w|Some(w[1]?-w[0]?)).collect()};
    if vals.is_empty(){return None;}
    let center=vals.iter().sum::<f64>()/vals.len() as f64;
    let mut m=Model{order,center,params:vec![0.0;p+q],sse:0.0,n:0,evals:1};
    let (_,sse,n)=filter(&m,y,0)?;if n<24{return None;}m.sse=sse;m.n=n;
    for step in [0.4,0.2,0.1,0.05,0.025,0.0125,0.00625]{
        for _ in 0..30{
            let mut changed=false;
            for j in 0..m.params.len(){
                let initial=m.params[j];let mut best=initial;let mut score=m.sse;
                for sign in [-1.0,1.0]{
                    let candidate=(initial+sign*step).clamp(-0.95,0.95);
                    if candidate==initial{continue;}
                    m.params[j]=candidate;m.evals+=1;
                    if let Some((_,s,n))=filter(&m,y,0){assert_eq!(n,m.n);if s<score{score=s;best=candidate;}}
                }
                m.params[j]=best;if score<m.sse{changed=true;m.sse=score;}
            }
            if !changed{break;}
        }
    }
    Some(m)
}
pub fn predict(m:&Model,newest_first:&[Option<f64>],h:usize)->Option<f64>{
    if newest_first.len()!=36||![1,3,6,12,24].contains(&h){return None;}
    let y=newest_first.iter().rev().copied().collect::<Vec<_>>();
    filter(m,&y,h+1).map(|v|v.0)
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn constant(){let y=vec![Some(0.3);120];for o in ORDERS{let m=fit(o,&y).unwrap();assert!(m.sse<1e-20);for h in [1,3,6,12,24]{assert!((predict(&m,&y[..36],h).unwrap()-0.3).abs()<1e-12);}}}
    #[test]fn integrated_drift(){let y=(0..100).map(|i|Some(i as f64*0.1)).collect::<Vec<_>>();let m=fit(Order(0,1,0),&y).unwrap();let hist=y[64..].iter().rev().copied().collect::<Vec<_>>();assert!((predict(&m,&hist,1).unwrap()-10.1).abs()<1e-10);}
    #[test]fn missing_calendar(){let m=Model{order:Order(0,1,0),center:0.1,params:vec![],sse:0.0,n:0,evals:0};let mut h=[None;36];h[2]=Some(1.0);assert!((predict(&m,&h,1).unwrap()-1.4).abs()<1e-12);}
    #[test]fn ar2_stationarity(){let y=(0..100).map(|i|Some((i as f64*0.3).sin())).collect::<Vec<_>>();let m=fit(Order(2,0,0),&y).unwrap();assert!(m.params.iter().all(|v|v.abs()<=0.95));assert!(m.sse.is_finite());}
}
