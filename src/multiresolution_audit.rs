//! C020 immutable source and matched-cohort verification; no model fitting.
use aevral::{weather::{self,Station},features::tournament::{deploy::{self,Coverage},artifact::SourceFingerprint,station::{StationBins,ConflictPolicy}}};
use std::path::Path;
pub const STATIONS:[&str;10]=["KSAN","PHNL","LPMA","WSSS","KPHX","SEQM","KORD","NZAA","KLAX","KSEA"];
const LOCK:&str=include_str!("../campaigns/019-global-pilot/cohort-lock.csv");
pub fn year(y:i64)->Result<i64,String>{weather::minute(&format!("{y}-01-01 00:00"))}
fn coverage_text(id:&str)->Result<&'static str,String>{
    Ok(match id{
        "KSAN"=>include_str!("../results/C019/coverage/KSAN/coverage.csv"),
        "PHNL"=>include_str!("../results/C019/coverage/PHNL/coverage.csv"),
        "LPMA"=>include_str!("../results/C019/coverage/LPMA/coverage.csv"),
        "WSSS"=>include_str!("../results/C019/coverage/WSSS/coverage.csv"),
        "KPHX"=>include_str!("../results/C019/coverage/KPHX/coverage.csv"),
        "SEQM"=>include_str!("../results/C019/coverage/SEQM/coverage.csv"),
        "KORD"=>include_str!("../results/C019/coverage/KORD/coverage.csv"),
        "NZAA"=>include_str!("../results/C019/coverage/NZAA/coverage.csv"),
        _=>return Err("unknown C019 station".into())
    })
}
fn source_config(id:&str)->Result<(&'static str,ConflictPolicy,Option<(usize,usize)>),String>{
    if id=="KLAX"{return Ok(("LAX",ConflictPolicy::Strict,None))}
    if id=="KSEA"{return Ok(("SEA",ConflictPolicy::LegacyExposed,None))}
    if !STATIONS.contains(&id){return Err("station outside C020".into())}
    let row=LOCK.lines().skip(1).find(|l|l.split(',').next()==Some(id)).ok_or("station absent from C019 lock")?;
    let v:Vec<_>=row.split(',').collect();
    if v.len()!=11||v[8]!="true"||v[10]!="accepted"{return Err("invalid C019 lock row".into())}
    Ok((v[1],ConflictPolicy::GlobalPilot,Some((v[4].parse::<usize>().map_err(|e|e.to_string())?,v[5].parse::<usize>().map_err(|e|e.to_string())?))))
}
fn name(provider:&str,y:i64)->String{
    if provider=="LAX"{format!("LAX-{y}-01-01-{}-01-01.csv",y+1)}else{format!("{provider}-{y}.csv")}
}
fn expected(id:&str,filename:&str)->Result<String,String>{
    let found=match id{
        "KLAX"|"KSEA"=>{
            let manifest=if id=="KLAX"{include_str!("../results/C018/snapshot.sha256")}else{include_str!("../results/AEV-015/snapshot.sha256")};
            manifest.lines().find_map(|l|{let mut w=l.split_whitespace();let h=w.next()?;let p=w.next()?;(p==filename).then_some(h)})
        },
        _=>coverage_text(id)?.lines().find_map(|l|{let mut w=l.split(',');if w.next()? !="source"||w.next()? !=filename{return None}w.next()})
    }.ok_or_else(||format!("unlocked source {filename}"))?;
    if found.len()!=64||!found.bytes().all(|v|v.is_ascii_hexdigit()){return Err("invalid source digest".into())}
    Ok(found.to_owned())
}
pub fn load(dir:&Path,id:&str)->Result<(StationBins,Vec<SourceFingerprint>),String>{
    let(provider,policy,old)=source_config(id)?;
    let paths=(2015..=2025).map(|y|dir.join(name(provider,y))).collect::<Vec<_>>();
    let(data,hashes)=deploy::load_verified(Station::new(provider)?,&paths,year(2015)?+60,year(2026)?-60,policy)?;
    if hashes.len()!=11{return Err("source count mismatch".into())}
    for s in &hashes{
        let actual=s.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>();
        if actual!=expected(id,&s.name)?{return Err(format!("source digest mismatch: {}",s.name))}
    }
    if let Some((a,b))=old{
        if deploy::coverage(&data,data.first,year(2025)?)?.matched!=a||deploy::coverage(&data,year(2025)?,year(2026)?)?.matched!=b{return Err("C019 cohort parity mismatch".into())}
    }
    Ok((data,hashes))
}
pub fn counts(data:&StationBins,y:i64)->Result<(Coverage,Coverage),String>{
    if !matches!(y,2024|2025){return Err("year outside frozen C020 folds".into())}
    Ok((deploy::coverage(data,data.first,year(y)?)?,deploy::coverage(data,year(y)?,year(y+1)?)?))
}
pub fn run(dir:&Path,id:&str)->Result<(),String>{
    let(data,hashes)=load(dir,id)?;
    for y in [2024,2025]{
        let(t,e)=counts(&data,y)?;
        if t.matched==0||e.matched==0{return Err("empty frozen cohort".into())}
        println!("cohort,{id},{y},{},{},{},{},{},{}",t.possible,t.temperature_complete,t.matched,e.possible,e.temperature_complete,e.matched);
    }
    for t in &data.quarantined{println!("conflict,{id},{}",weather::format_minute(*t)?);}
    for h in hashes{println!("source,{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>());}
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn frozen_sources(){
        assert!(source_config("SPJC").is_err());
        for id in STATIONS{let(p,_,_)=source_config(id).unwrap();for y in 2015..=2025{assert_eq!(expected(id,&name(p,y)).unwrap().len(),64);}}
    }
}
