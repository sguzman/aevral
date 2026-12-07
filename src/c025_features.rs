//! C025 deterministic atmospheric feature primitives. No targets or fitted parameters.
pub const VARIABLES: usize = 6;
pub const SIDE: usize = 25;
pub const CELLS: usize = SIDE*SIDE;
pub const LAGS: [i64;4] = [6,12,24,48];
pub const CENTER_WIDTH: usize = 42;
pub const SPATIAL_WIDTH: usize = 100;
pub type Patch = [f32;CELLS];
#[derive(Clone,Debug)]
pub struct Frame {pub center:[f64;VARIABLES], pub spatial:[f64;25]}
pub fn decode(bytes:&[u8],hours:usize)->Result<Vec<f32>,String>{
    let n=hours.checked_mul(CELLS).and_then(|n|n.checked_mul(4)).ok_or("size overflow")?;
    if bytes.len()!=n{return Err("wrong cube length".into())}
    let values:Vec<_>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
    if values.iter().any(|v|!v.is_finite()){return Err("nonfinite grid value".into())}
    Ok(values)
}
pub fn frame(p:&[&[f32];VARIABLES])->Result<Frame,String>{
    if p.iter().any(|v|v.len()!=CELLS||v.iter().any(|x|!x.is_finite())){return Err("invalid patch".into())}
    let mut center=[0.;VARIABLES];let mut spatial=[0.;25];
    for (j,v) in p.iter().enumerate(){
        let c=v[12*SIDE+12] as f64;center[j]=c;
        let(mut inner,mut outer)=(0.,0.);
        for y in 0..SIDE{for x in 0..SIDE{
            if (8..=16).contains(&y)&&(8..=16).contains(&x){inner+=v[y*SIDE+x] as f64;}else{outer+=v[y*SIDE+x] as f64;}
        }}
        spatial[j*4]=inner/81.-c;
        spatial[j*4+1]=outer/544.-c;
        spatial[j*4+2]=(v[12*SIDE+13] as f64-v[12*SIDE+11] as f64)/6000.;
        spatial[j*4+3]=(v[11*SIDE+12] as f64-v[13*SIDE+12] as f64)/6000.;
    }
    spatial[24]=-3600.*(center[3]*spatial[2]+center[4]*spatial[3]);
    Ok(Frame{center,spatial})
}
pub fn features(origin:i64,frames:&[(i64,Frame);4])->Result<([f64;CENTER_WIDTH],[f64;SPATIAL_WIDTH]),String>{
    if origin%60!=0{return Err("off-hour origin".into())}
    let mut b=[0.;CENTER_WIDTH];let mut c=[0.;SPATIAL_WIDTH];
    for (i,(t,f)) in frames.iter().enumerate(){
        if origin.checked_sub(LAGS[i]*60)!=Some(*t){return Err("wrong historical lag".into())}
        if f.center.iter().chain(f.spatial.iter()).any(|v|!v.is_finite()){return Err("nonfinite frame".into())}
        b[i*6..i*6+6].copy_from_slice(&f.center);
        c[i*25..i*25+25].copy_from_slice(&f.spatial);
    }
    for i in 0..3{for j in 0..6{b[24+i*6+j]=(frames[i].1.center[j]-frames[i+1].1.center[j])/(LAGS[i+1]-LAGS[i]) as f64;}}
    Ok((b,c))
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn constant(){let p=[2.;CELLS];let f=frame(&[&p;6]).unwrap();assert_eq!(f.center,[2.;6]);assert_eq!(f.spatial,[0.;25]);}
 #[test]fn signs_and_advection(){let mut t=[0.;CELLS];for y in 0..25{for x in 0..25{t[y*25+x]=x as f32-2.*y as f32;}}let u=[3.;CELLS];let v=[4.;CELLS];let f=frame(&[&t,&u,&u,&u,&v,&u]).unwrap();assert!((f.spatial[2]-1./3000.).abs()<1e-12);assert!((f.spatial[3]-2./3000.).abs()<1e-12);assert!((f.spatial[24]+13.2).abs()<1e-12);}
 #[test]fn ring(){let mut p=[4.;CELLS];for y in 8..=16{for x in 8..=16{p[y*25+x]=2.;}}let f=frame(&[&p;6]).unwrap();assert_eq!(f.spatial[0],0.);assert_eq!(f.spatial[1],2.);}
 #[test]fn time(){let origin=6000;let mut f=std::array::from_fn(|i|(origin-LAGS[i]*60,Frame{center:[-2.*LAGS[i] as f64;6],spatial:[i as f64;25]}));let(b,c)=features(origin,&f).unwrap();assert_eq!(&b[24..],&[2.;18]);assert_eq!(&c[75..],&[3.;25]);f[0].0=origin;assert!(features(origin,&f).is_err());}
 #[test]fn malformed(){assert!(decode(&[0;4],1).is_err());let mut p=[0.;CELLS];p[1]=f32::NAN;assert!(frame(&[&p;6]).is_err());let b=vec![0;CELLS*4];assert_eq!(decode(&b,1).unwrap(),vec![0.;CELLS]);}
}
