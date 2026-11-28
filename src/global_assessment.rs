//! C019 frozen matched-cohort assessment. No architecture tuning.
use crate::{global_audit,lax_assessment::Metric};
use aevral::{weather,features::tournament::{deploy::{self,ForecastBundle},artifact::{Recipe,SourceFingerprint},station::StationBins,p13::SUPPORT}};
use std::{path::Path,fs::{self,File},io::{BufWriter,Write}};
const LOCK:&str=include_str!("../campaigns/019-global-pilot/cohort-lock.csv");
const Y:usize=24;
fn err(e:std::io::Error)->String{e.to_string()}
fn calendar(t:i64)->Result<(usize,usize),String>{
    let s=weather::format_minute(t)?;
    let m=s[5..7].parse::<usize>().map_err(|e|e.to_string())?;
    let h=s[11..13].parse::<usize>().map_err(|e|e.to_string())?;
    Ok((m-1,h))
}
fn climatology(data:&StationBins,cutoff:i64)->Result<([[f64;24];12],[[usize;24];12]),String>{
    let mut sums=[[0.;24];12];let mut counts=[[0usize;24];12];
    for (i,b) in data.bins.iter().enumerate(){
        let t=data.first+i as i64*60;
        if t>=cutoff{break}
        if let Some(v)=b.and_then(|w|w.temperature).filter(|v|v.is_finite()){
            let(m,h)=calendar(t)?;sums[m][h]+=v;counts[m][h]+=1;
        }
    }
    for m in 0..12{for h in 0..24{
        if counts[m][h]==0{return Err("empty training climatology cell".into())}
        sums[m][h]/=counts[m][h] as f64;
    }}
    Ok((sums,counts))
}
fn archived(icao:&str)->Result<&'static str,String>{
    Ok(match icao{
        "KSAN"=>include_str!("../results/C019/coverage/KSAN/coverage.csv"),
        "PHNL"=>include_str!("../results/C019/coverage/PHNL/coverage.csv"),
        "LPMA"=>include_str!("../results/C019/coverage/LPMA/coverage.csv"),
        "WSSS"=>include_str!("../results/C019/coverage/WSSS/coverage.csv"),
        "KPHX"=>include_str!("../results/C019/coverage/KPHX/coverage.csv"),
        "SEQM"=>include_str!("../results/C019/coverage/SEQM/coverage.csv"),
        "KORD"=>include_str!("../results/C019/coverage/KORD/coverage.csv"),
        "NZAA"=>include_str!("../results/C019/coverage/NZAA/coverage.csv"),
        _=>return Err("station not locked for fitting".into())
    })
}
fn check_hashes(icao:&str,hashes:&[SourceFingerprint])->Result<(),String>{
    let expected=archived(icao)?.lines().filter(|l|l.starts_with("source,")).collect::<Vec<_>>();
    let actual=hashes.iter().map(|s|format!("source,{},{}",s.name,s.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>())).collect::<Vec<_>>();
    if expected.len()!=11||actual.len()!=11||!expected.iter().zip(&actual).all(|(a,b)|*a==b.as_str()){return Err("source hashes differ from frozen coverage audit".into())}
    Ok(())
}
fn locked(icao:&str,model:&str)->Result<(&'static str,usize,usize),String>{
    let row=LOCK.lines().skip(1).find(|l|l.split(',').next()==Some(icao)).ok_or("unknown station")?;
    let v=row.split(',').collect::<Vec<_>>();
    if v.len()!=11{return Err("malformed cohort lock".into())}
    let allow=match model{"mlp"=>v[8],"p13"=>v[9],_=>return Err("unknown recipe".into())};
    if allow!="true"{return Err("recipe not authorized by frozen cohort".into())}
    Ok((v[1],v[4].parse::<usize>().map_err(|e|e.to_string())?,v[5].parse::<usize>().map_err(|e|e.to_string())?))
}
pub fn run(dir:&Path,icao:&str,out:&Path,id:&str)->Result<(),String>{
    let(provider,train_n,eval_n)=locked(icao,id)?;
    let cutoff=weather::minute("2025-01-01 00:00")?;
    let end=weather::minute("2026-01-01 00:00")?;
    let(data,hashes)=global_audit::load(dir,provider)?;
    check_hashes(icao,&hashes)?;
    if deploy::coverage(&data,data.first,cutoff)?.matched!=train_n||deploy::coverage(&data,cutoff,end)?.matched!=eval_n{return Err("frozen cohort count mismatch".into())}
    let(clim,counts)=climatology(&data,cutoff)?;
    fs::create_dir(out).map_err(err)?;
    let mut co=BufWriter::new(File::create(out.join("climatology.csv")).map_err(err)?);
    writeln!(co,"month,hour,count,mean").map_err(err)?;
    for m in 0..12{for h in 0..24{writeln!(co,"{},{h},{},{}",m+1,counts[m][h],clim[m][h]).map_err(err)?;}}
    co.flush().map_err(err)?;
    let prob=id=="p13";
    let recipe=if prob{Recipe::P13}else{Recipe::Mlp};
    let model=ForecastBundle::train_chronological(&data,cutoff,recipe,if prob{Some((2022,2024))}else{None})?;
    model.artifact(hashes)?.save(&out.join("model.aev"))?;
    let model=ForecastBundle::load(&out.join("model.aev"))?;
    let mut pooled:[[Metric;25];4]=std::array::from_fn(|_|std::array::from_fn(|_|Metric::default()));
    let mut quarters:[[Metric;4];4]=std::array::from_fn(|_|std::array::from_fn(|_|Metric::default()));
    let names=[id,"persistence","daily","climatology"];
    let mut preds=BufWriter::new(File::create(out.join("predictions.csv")).map_err(err)?);
    writeln!(preds,"origin,lead,target,persistence,daily,climatology,point,I,L,R,M").map_err(err)?;
    let mut dist=if prob{Some(BufWriter::new(File::create(out.join("distribution.csv")).map_err(err)?))}else{None};
    if let Some(d)=&mut dist{write!(d,"origin,lead").map_err(err)?;for j in 0..SUPPORT{write!(d,",s{j}").map_err(err)?;}writeln!(d).map_err(err)?;}
    let n=model.evaluate_batch(&data,cutoff,end,false,|r,p,b,s|{
        for h in 0..Y{
            let(m,hour)=calendar(r.input.origin+60*(h+1)as i64)?;
            let y=r.target[h];let last=r.input.recent[Y-1];let daily=r.input.recent[h];let c=clim[m][hour];
            let values=[p[h],last,daily,c];
            let v=s.map(|x|&x[h]);
            for j in 0..4{let support=if j==0{v}else{None};pooled[j][0].add(y,values[j],support)?;pooled[j][h+1].add(y,values[j],support)?;quarters[j][m/3].add(y,values[j],support)?;}
            write!(preds,"{},{},{y},{last},{daily},{c},{}",r.input.origin,h+1,p[h]).map_err(err)?;
            if let Some(b)=b{for member in b{write!(preds,",{}",member[h]).map_err(err)?;}}else{write!(preds,",,,,").map_err(err)?;}
            writeln!(preds).map_err(err)?;
            if let (Some(d),Some(v))=(&mut dist,v){write!(d,"{},{}",r.input.origin,h+1).map_err(err)?;for x in v{write!(d,",{x}").map_err(err)?;}writeln!(d).map_err(err)?;}
        }Ok(())
    })?;
    if n!=eval_n||pooled.iter().any(|p|p[0].n!=n*Y)||quarters.iter().any(|q|q.iter().map(|x|x.n).sum::<usize>()!=n*Y){return Err("assessment denominator mismatch".into())}
    preds.flush().map_err(err)?;if let Some(d)=&mut dist{d.flush().map_err(err)?;}
    let header="model,lead,n,mae,rmse,crps,coverage50,width50,coverage80,width80,coverage90,width90,coverage95,width95";
    let mut metrics=BufWriter::new(File::create(out.join("metrics.csv")).map_err(err)?);
    writeln!(metrics,"{header}").map_err(err)?;
    let mut qout=BufWriter::new(File::create(out.join("quarter-metrics.csv")).map_err(err)?);
    writeln!(qout,"{}",header.replace("lead","quarter")).map_err(err)?;
    for j in 0..4{for h in 0..=Y{pooled[j][h].write(&mut metrics,names[j],h,j==0&&prob)?;}for q in 0..4{quarters[j][q].write(&mut qout,names[j],q+1,j==0&&prob)?;}}
    metrics.flush().map_err(err)?;qout.flush().map_err(err)?;
    println!("global-assessment,{icao},{id},{n},pass");Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    use aevral::{covariates::Weather,weather::Station};
    #[test]fn frozen_permissions(){
        assert_eq!(locked("PHNL","p13").unwrap(),("PHNL",79882,8306));
        assert!(locked("SPJC","mlp").is_err());assert!(locked("NZAA","p13").is_err());assert!(locked("SCAR","mlp").is_err());
    }
    #[test]fn climatology_excludes_assessment(){
        let first=weather::minute("2024-01-01 00:00").unwrap()+60;
        let cutoff=weather::minute("2025-01-01 00:00").unwrap();
        let last=cutoff+60;
        let bins=(0..=((last-first)/60)).map(|i|{let t=first+i*60;Some(Weather{minute:t,temperature:Some(if t<cutoff{12.}else{999.}),dew_c:None,pressure_hpa:None,wind_ms:None})}).collect();
        let data=StationBins{station:Station::new("PHNL").unwrap(),first,last,bins,quarantined:vec![]};
        let(c,n)=climatology(&data,cutoff).unwrap();
        assert!(c.iter().flatten().all(|&v|v==12.));assert_eq!(n.iter().flatten().sum::<usize>(),((cutoff-first)/60)as usize);
    }
}
