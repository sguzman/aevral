//! C020 causal, disjoint older-history blocks and training-only normalization.
use aevral::covariates::Weather;

pub const BASE:usize=80;
pub const BLOCKS:usize=35;
pub const EXTRA:usize=BLOCKS*3;
pub const WIDE:usize=BASE+EXTRA;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Recipe{Base,Wide,Mr14,Mr91,Mr364}
impl Recipe{
    pub const ALL:[Self;5]=[Self::Base,Self::Wide,Self::Mr14,Self::Mr91,Self::Mr364];
    pub fn parse(s:&str)->Result<Self,String>{
        Self::ALL.into_iter().find(|r|r.name()==s).ok_or_else(||format!("unknown C020 recipe {s}"))
    }
    pub fn name(self)->&'static str{match self{Self::Base=>"base80",Self::Wide=>"wide-control",Self::Mr14=>"mr14",Self::Mr91=>"mr91",Self::Mr364=>"mr364"}}
    pub fn active(self)->usize{match self{Self::Base|Self::Wide=>0,Self::Mr14=>11,Self::Mr91=>22,Self::Mr364=>35}}
    pub fn width(self)->usize{if self==Self::Base{BASE}else{WIDE}}
}
/// Half-open hourly lags from newest to oldest, disjoint from the 72-hour base.
pub fn block(j:usize)->(usize,usize){
    assert!(j<BLOCKS);
    let (lo,width)=if j<11{(72+j*24,24)}else if j<22{(336+(j-11)*168,168)}else{(2184+(j-22)*504,504)};
    (lo,lo+width)
}
#[derive(Clone,Copy,Debug,Default)]
struct Moment{n:usize,sum:f64,sq:f64}
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct Summary{pub mean:Option<f64>,pub sd:Option<f64>,pub coverage:f64}
impl Summary{
    fn values(self)->[Option<f64>;3]{[self.mean,self.sd,Some(self.coverage)]}
}
pub struct Prefix{moments:Vec<Moment>}
impl Prefix{
    /// Input is a sequence of completed hour bins, not raw irregular reports.
    pub fn new(bins:&[Option<Weather>])->Self{
        let mut moments=Vec::with_capacity(bins.len()+1);
        moments.push(Moment::default());
        for b in bins{
            let mut m=*moments.last().unwrap();
            if let Some(v)=b.and_then(|r|r.temperature).filter(|v|v.is_finite()){
                m.n+=1;m.sum+=v;m.sq+=v*v;
            }
            moments.push(m);
        }
        Self{moments}
    }
    pub fn summary(&self,i:usize,lo:usize,hi:usize)->Summary{
        assert!(i+1<self.moments.len()&&lo<hi&&lo>=72);
        // lag l corresponds to bin i-l. Negative indices are unavailable.
        let left=(i+1).saturating_sub(hi);
        let right=(i+1).saturating_sub(lo);
        let a=self.moments[left];let b=self.moments[right];
        let n=b.n-a.n;let width=hi-lo;
        let coverage=n as f64/width as f64;
        if n*4<width*3{return Summary{mean:None,sd:None,coverage}}
        let mean=(b.sum-a.sum)/n as f64;
        let variance=((b.sq-a.sq)/n as f64-mean*mean).max(0.);
        Summary{mean:Some(mean),sd:Some(variance.sqrt()),coverage}
    }
    pub fn at(&self,i:usize)->[Summary;BLOCKS]{
        std::array::from_fn(|j|{let(lo,hi)=block(j);self.summary(i,lo,hi)})
    }
}
#[derive(Clone,Copy,Debug,Default)]
struct Running{n:usize,mean:f64,m2:f64}
impl Running{
    fn add(&mut self,v:f64){
        self.n+=1;let delta=v-self.mean;self.mean+=delta/self.n as f64;self.m2+=delta*(v-self.mean);
    }
    fn finish(self)->Column{
        let sd=if self.n==0{0.}else{(self.m2/self.n as f64).max(0.).sqrt()};
        Column{mean:self.mean,sd:if sd<=1e-12{1.}else{sd},observed:self.n}
    }
}
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct Column{pub mean:f64,pub sd:f64,pub observed:usize}
#[derive(Clone,Debug,PartialEq)]
pub struct Scaler{pub columns:[Column;EXTRA]}
impl Scaler{
    /// Only caller-supplied training origin indices are permitted.
    pub fn fit(prefix:&Prefix,train_indices:impl IntoIterator<Item=usize>)->Result<Self,String>{
        let mut running=[Running::default();EXTRA];let mut n=0;
        for i in train_indices{
            if i+1>=prefix.moments.len(){return Err("origin outside prefix".into())}
            n+=1;
            for (j,b) in prefix.at(i).into_iter().enumerate(){
                for (k,v) in b.values().into_iter().enumerate(){
                    if let Some(v)=v{if !v.is_finite(){return Err("nonfinite history statistic".into())}running[3*j+k].add(v);}
                }
            }
        }
        if n==0{return Err("empty C020 training cohort".into())}
        Ok(Self{columns:running.map(Running::finish)})
    }
    pub fn encode(&self,recipe:Recipe,base:&[f64;BASE],older:&[Summary;BLOCKS])->Vec<f64>{
        let mut out=base.to_vec();
        if recipe==Recipe::Base{return out}
        out.resize(WIDE,0.);
        for (j,b) in older.iter().take(recipe.active()).enumerate(){
            for(k,v)in b.values().into_iter().enumerate(){
                let s=self.columns[3*j+k];
                // Unobserved training columns have no fitted transform.
                out[BASE+3*j+k]=if s.observed==0{0.}else{v.map_or(0.,|a|(a-s.mean)/s.sd)};
            }
        }
        out
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn bins(n:usize)->Vec<Option<Weather>>{
        (0..n).map(|i|if i%13==0{None}else{Some(Weather{minute:i as i64*60,temperature:Some(18.+(i%101)as f64/5.),dew_c:None,pressure_hpa:None,wind_ms:None})}).collect()
    }
    fn near(a:f64,b:f64){assert!((a-b).abs()<1e-7,"{a} != {b}")}
    #[test]fn fixed_layout(){
        assert_eq!(block(0),(72,96));assert_eq!(block(10),(312,336));
        assert_eq!(block(11),(336,504));assert_eq!(block(21),(2016,2184));
        assert_eq!(block(22),(2184,2688));assert_eq!(block(34),(8232,8736));
        for j in 1..BLOCKS{assert_eq!(block(j-1).1,block(j).0);}
        assert_eq!(WIDE,185);
    }
    #[test]fn prefix_matches_naive_including_archive_boundary(){
        let bins=bins(10000);let p=Prefix::new(&bins);
        for i in [71,72,95,100,335,2183,8735,9999]{
            for j in 0..BLOCKS{
                let(lo,hi)=block(j);let s=p.summary(i,lo,hi);
                let v:Vec<_>=(lo..hi).filter_map(|l|i.checked_sub(l).and_then(|k|bins[k]).and_then(|b|b.temperature)).collect();
                near(s.coverage,v.len()as f64/(hi-lo)as f64);
                if v.len()*4<(hi-lo)*3{assert_eq!(s.mean,None);assert_eq!(s.sd,None);}
                else{let m=v.iter().sum::<f64>()/v.len()as f64;let sd=(v.iter().map(|a|(a-m).powi(2)).sum::<f64>()/v.len()as f64).sqrt();near(s.mean.unwrap(),m);near(s.sd.unwrap(),sd);}
            }
        }
    }
    #[test]fn threshold_exact_and_missing(){
        let mut b=vec![None;100];for i in 4..22{b[i]=Some(Weather{minute:i as i64*60,temperature:Some(20.),dew_c:None,pressure_hpa:None,wind_ms:None});}
        let s=Prefix::new(&b).summary(99,72,96);
        near(s.coverage,0.75);near(s.mean.unwrap(),20.);near(s.sd.unwrap(),0.);
        b[4]=None;assert!(Prefix::new(&b).summary(99,72,96).mean.is_none());
    }
    #[test]fn future_mutation_cannot_change_history_or_scaler(){
        let b=bins(10000);let p=Prefix::new(&b);let mut changed=b.clone();
        for x in changed[9001..].iter_mut().flatten(){x.temperature=Some(9999.);}
        let q=Prefix::new(&changed);
        for i in [71,333,8735,9000]{assert_eq!(p.at(i),q.at(i));}
        let a=Scaler::fit(&p,(71..=9000).step_by(17)).unwrap();
        let b=Scaler::fit(&q,(71..=9000).step_by(17)).unwrap();assert_eq!(a,b);
        for r in Recipe::ALL{
            let x=a.encode(r,&[1.;BASE],&p.at(9000));
            assert_eq!(x.len(),r.width());assert_eq!(&x[..BASE],&[1.;BASE]);
            if r!=Recipe::Base{assert!(x[BASE+r.active()*3..].iter().all(|v|*v==0.));}
            assert!(x.iter().all(|v|v.is_finite()));
        }
    }
    #[test]fn absent_history_is_neutral_with_coverage_feature(){
        let p=Prefix::new(&bins(10000));let s=Scaler::fit(&p,9000..9100).unwrap();
        let x=s.encode(Recipe::Mr364,&[0.;BASE],&p.at(71));
        for j in 0..BLOCKS{assert_eq!(x[BASE+3*j],0.);assert_eq!(x[BASE+3*j+1],0.);}
    }
}
