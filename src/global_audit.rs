//! C019 fixed-period station eligibility audit. Does not fit models.
use aevral::{weather::{self,Station},features::tournament::{deploy::{self,Coverage},station::{ConflictPolicy,StationBins}}};
use std::path::Path;
const FIRST:i64=2015;
fn t(y:i64,m:u8)->Result<i64,String>{weather::minute(&format!("{y}-{m:02}-01 00:00"))}
fn fraction(c:&Coverage,min:usize)->bool{c.possible>0&&c.matched*100>=c.possible*min}
fn eligible(train:&Coverage,years:&[Coverage],assessment:&Coverage,quarters:&[Coverage])->(bool,bool){
    let mlp=train.matched>=30000&&years.iter().filter(|c|fraction(c,40)).count()>=5&&fraction(assessment,60)&&quarters.len()==4&&quarters.iter().all(|c|fraction(c,40));
    let p13=mlp&&years.len()==10&&years[7..10].iter().all(|c|fraction(c,40));
    (mlp,p13)
}
fn print_row(label:&str,c:&Coverage){println!("coverage,{label},{},{},{}",c.possible,c.temperature_complete,c.matched);}
pub fn load(dir:&Path,id:&str)->Result<(StationBins,Vec<aevral::features::tournament::artifact::SourceFingerprint>),String>{
    let station=Station::new(id)?;
    let paths=(FIRST..=2025).map(|y|dir.join(format!("{id}-{y}.csv"))).collect::<Vec<_>>();
    deploy::load_verified(station,&paths,t(FIRST,1)?+60,t(2026,1)?-60,ConflictPolicy::GlobalPilot)
}
pub fn run(dir:&Path,id:&str)->Result<(),String>{
    let(data,hashes)=load(dir,id)?;
    let train=deploy::coverage(&data,data.first,t(2025,1)?)?;
    let assessment=deploy::coverage(&data,t(2025,1)?,t(2026,1)?)?;
    println!("kind,period,possible,temperature_complete,matched");
    print_row("train",&train);
    let mut years=Vec::new();
    for y in FIRST..=2025{
        let c=deploy::coverage(&data,t(y,1)?.max(data.first),t(y+1,1)?)?;
        print_row(&y.to_string(),&c);
        if y<2025{years.push(c);}
        let start=t(y,1)?+60;
        let end=t(y+1,1)?.min(data.last);
        let a=((start-data.first)/60) as usize;
        let b=((end-data.first)/60) as usize+1;
        let bins=&data.bins[a..b];
        println!("bins,{y},{},{},{},{}",bins.len(),bins.iter().filter(|r|r.is_none()).count(),bins.iter().filter(|r|r.is_some_and(|w|w.temperature.is_none())).count(),bins.iter().filter(|r|r.is_some_and(|w|w.dew_c.is_none()||w.pressure_hpa.is_none()||w.wind_ms.is_none())).count());
    }
    let mut quarters=Vec::new();
    for (q,m) in [1,4,7,10].into_iter().enumerate(){
        let end=if m==10{t(2026,1)?}else{t(2025,m+3)?};
        let c=deploy::coverage(&data,t(2025,m)?,end)?;
        print_row(&format!("2025Q{}",q+1),&c);
        quarters.push(c);
    }
    let(mlp,p13)=eligible(&train,&years,&assessment,&quarters);
    println!("eligible,{id},{mlp},{p13}");
    println!("quarantined,{id},{}",data.quarantined.len());
    for &t in &data.quarantined{println!("conflict,{id},{}",weather::format_minute(t)?);}
    for s in hashes{println!("source,{},{}",s.name,s.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    fn c(p:usize,m:usize)->Coverage{Coverage{possible:p,temperature_complete:m,matched:m}}
    #[test]fn eligibility_thresholds(){
        let mut years=(0..10).map(|_|c(8000,4000)).collect::<Vec<_>>();
        let mut q=(0..4).map(|_|c(2000,800)).collect::<Vec<_>>();
        assert_eq!(eligible(&c(80000,40000),&years,&c(8000,4800),&q),(true,true));
        years[7]=c(8000,3199);
        assert_eq!(eligible(&c(80000,40000),&years,&c(8000,4800),&q),(true,false));
        q[0]=c(2000,799);
        assert_eq!(eligible(&c(80000,40000),&years,&c(8000,4800),&q),(false,false));
    }
}
