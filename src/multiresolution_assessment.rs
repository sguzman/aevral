//! C020 paired fixed-recipe training and matched historical scoring.
use crate::{lax_assessment::Metric,multiresolution::{self as mr,Prefix,Recipe,Scaler},multiresolution_audit as audit};
use aevral::{dense::Dense,weather,features::tournament::{self,deploy,TrainingRow,EvaluationRow}};
use std::{fs::{self,File},io::{BufWriter,Write},path::Path,time::Instant};
const Y:usize=24;
fn io(e:std::io::Error)->String{e.to_string()}
fn index(origin:i64,first:i64)->Result<usize,String>{
    let delta=origin-first;
    if delta<0||delta%60!=0{return Err("invalid origin index".into())}
    Ok((delta/60)as usize)
}
fn fit(rows:&[TrainingRow],inputs:&[Vec<f64>],recipe:Recipe)->Result<Dense,String>{
    if rows.is_empty()||rows.len()!=inputs.len()||inputs.iter().any(|x|x.len()!=recipe.width()||x.iter().any(|v|!v.is_finite())){return Err("invalid fit inputs".into())}
    let mut model=Dense::new(&[recipe.width(),64,Y],42);
    let mut order:Vec<_>=(0..rows.len()).collect();let mut rng=42u64;
    for epoch in 1..=30{
        for i in (1..order.len()).rev(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;order.swap(i,(rng%(i as u64+1))as usize);}
        let mut loss=0.;
        for &i in &order{loss+=model.train_step(&inputs[i],&rows[i].normalized_target,0.005);}
        if !loss.is_finite()||!model.finite(){return Err("nonfinite C020 fit".into())}
        println!("fit,{},{epoch},{:.8}",recipe.name(),loss/rows.len()as f64);
    }
    Ok(model)
}
fn check_lock(path:&Path,id:&str,y:i64,train:usize,eval:usize)->Result<(),String>{
    let s=fs::read_to_string(path).map_err(io)?;
    let mut rows=s.lines().skip(1).filter(|l|{let mut c=l.split(',');c.next()==Some(id)&&c.next().and_then(|v|v.parse::<i64>().ok())==Some(y)});
    let v=rows.next().ok_or("missing C020 frozen cohort")?.split(',').collect::<Vec<_>>();
    if rows.next().is_some()||v.len()!=8||v[4].parse::<usize>().ok()!=Some(train)||v[7].parse::<usize>().ok()!=Some(eval){return Err("C020 frozen cohort mismatch".into())}
    Ok(())
}
fn encode_train(rows:&[TrainingRow],prefix:&Prefix,scaler:&Scaler,recipe:Recipe,first:i64)->Result<Vec<Vec<f64>>,String>{
    rows.iter().map(|r|Ok(scaler.encode(recipe,&r.input.x,&prefix.at(index(r.input.origin,first)?)))).collect()
}
fn score(out:&Path,recipe:Recipe,model:&Dense,eval:&[EvaluationRow],prefix:&Prefix,scaler:&Scaler,first:i64,mean:f64,sd:f64)->Result<(),String>{
    let mut m:[Metric;25]=std::array::from_fn(|_|Metric::default());
    let mut daily:[Metric;25]=std::array::from_fn(|_|Metric::default());
    let mut q:[Metric;4]=std::array::from_fn(|_|Metric::default());
    let mut qd:[Metric;4]=std::array::from_fn(|_|Metric::default());
    let mut preds=BufWriter::new(File::create(out.join("predictions.csv")).map_err(io)?);
    writeln!(preds,"origin,lead,target,daily,point").map_err(io)?;
    for r in eval{
        let x=scaler.encode(recipe,&r.input.x,&prefix.at(index(r.input.origin,first)?));
        let p=model.predict(&x);
        for h in 0..Y{
            let y=r.target[h];let d=r.input.recent[h];let v=p[h]*sd+mean;
            let t=r.input.origin+(h+1)as i64*60;
            let month=weather::format_minute(t)?[5..7].parse::<usize>().map_err(|e|e.to_string())?;
            let quarter=(month-1)/3;
            m[0].add(y,v,None)?;m[h+1].add(y,v,None)?;daily[0].add(y,d,None)?;daily[h+1].add(y,d,None)?;
            q[quarter].add(y,v,None)?;qd[quarter].add(y,d,None)?;
            writeln!(preds,"{},{},{y},{d},{v}",r.input.origin,h+1).map_err(io)?;
        }
    }
    preds.flush().map_err(io)?;
    if m[0].n!=eval.len()*Y{return Err("score count mismatch".into())}
    let header="model,lead,n,mae,rmse,crps,coverage50,width50,coverage80,width80,coverage90,width90,coverage95,width95";
    let mut metrics=BufWriter::new(File::create(out.join("metrics.csv")).map_err(io)?);
    writeln!(metrics,"{header}").map_err(io)?;
    for h in 0..=Y{m[h].write(&mut metrics,recipe.name(),h,false)?;daily[h].write(&mut metrics,"daily",h,false)?;}
    metrics.flush().map_err(io)?;
    let mut quarters=BufWriter::new(File::create(out.join("quarter-metrics.csv")).map_err(io)?);
    writeln!(quarters,"{}",header.replace("lead","quarter")).map_err(io)?;
    for j in 0..4{q[j].write(&mut quarters,recipe.name(),j+1,false)?;qd[j].write(&mut quarters,"daily",j+1,false)?;}
    quarters.flush().map_err(io)?;
    Ok(())
}
pub fn run(dir:&Path,id:&str,y:i64,lock:&Path,out:&Path)->Result<(),String>{
    let(data,hashes)=audit::load(dir,id)?;
    let(t,e)=audit::counts(&data,y)?;
    check_lock(lock,id,y,t.matched,e.matched)?;
    let cutoff=audit::year(y)?;let end=audit::year(y+1)?;
    let(train,base_scale)=tournament::prepare_training(&data.bins,data.first,cutoff)?;
    let eval=deploy::evaluation(&data,cutoff,end,base_scale)?;
    if train.len()!=t.matched||eval.len()!=e.matched{return Err("prepared cohort mismatch".into())}
    let prefix=Prefix::new(&data.bins);
    let train_ix=train.iter().map(|r|index(r.input.origin,data.first)).collect::<Result<Vec<_>,_>>()?;
    let eval_ix=eval.iter().map(|r|index(r.input.origin,data.first)).collect::<Result<Vec<_>,_>>()?;
    let scaler=Scaler::fit(&prefix,train_ix.iter().copied())?;
    fs::create_dir(out).map_err(io)?;
    let mut source=BufWriter::new(File::create(out.join("source.csv")).map_err(io)?);
    writeln!(source,"filename,sha256").map_err(io)?;
    for h in hashes{writeln!(source,"{},{}",h.name,h.sha256.iter().map(|b|format!("{b:02x}")).collect::<String>()).map_err(io)?;}
    source.flush().map_err(io)?;
    let scales=base_scale.values();let mut base=BufWriter::new(File::create(out.join("base-scales.csv")).map_err(io)?);
    writeln!(base,"index,value").map_err(io)?;
    for(i,v)in scales.iter().enumerate(){writeln!(base,"{i},{v}").map_err(io)?;}
    base.flush().map_err(io)?;
    let mut extra=BufWriter::new(File::create(out.join("extra-scales.csv")).map_err(io)?);
    writeln!(extra,"block,lag_start,lag_end,column,mean,sd,train_observed,eval_observed").map_err(io)?;
    let mut avail=[0usize;mr::EXTRA];
    for i in eval_ix{for(j,b)in prefix.at(i).iter().enumerate(){avail[3*j]+=usize::from(b.mean.is_some());avail[3*j+1]+=usize::from(b.sd.is_some());avail[3*j+2]+=1;}}
    for(j,s)in scaler.columns.iter().enumerate(){let(lo,hi)=mr::block(j/3);writeln!(extra,"{},{lo},{hi},{},{},{},{},{}",j/3,["mean","sd","coverage"][j%3],s.mean,s.sd,s.observed,avail[j]).map_err(io)?;}
    extra.flush().map_err(io)?;
    let mut status=BufWriter::new(File::create(out.join("status.csv")).map_err(io)?);
    writeln!(status,"icao,year,recipe,train_origins,eval_origins,parameters,fit_seconds,status").map_err(io)?;
    for recipe in Recipe::ALL{
        let root=out.join(recipe.name());fs::create_dir(&root).map_err(io)?;
        let inputs=encode_train(&train,&prefix,&scaler,recipe,data.first)?;
        let start=Instant::now();
        let model=fit(&train,&inputs,recipe)?;
        let seconds=start.elapsed().as_secs_f64();
        drop(inputs);
        let bytes=model.to_bytes()?;fs::write(root.join("model.dense"),&bytes).map_err(io)?;
        let reloaded=Dense::from_bytes(&fs::read(root.join("model.dense")).map_err(io)?,&[recipe.width(),64,Y])?;
        if model.parameters()!=if recipe==Recipe::Base{6744}else{13464}||reloaded.to_bytes()?!=bytes{return Err("model reload mismatch".into())}
        score(&root,recipe,&reloaded,&eval,&prefix,&scaler,data.first,scales[0],scales[1])?;
        writeln!(status,"{id},{y},{},{},{},{},{seconds:.3},success",recipe.name(),train.len(),eval.len(),model.parameters()).map_err(io)?;
        status.flush().map_err(io)?;
        println!("c020-fit,{id},{y},{},{},{},pass",recipe.name(),train.len(),eval.len());
    }
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    use aevral::features::tournament::{Incumbent,OriginInput,Predictor};
    #[test]fn base80_exact_incumbent_parity(){
        let rows=(0..8).map(|i|TrainingRow{input:OriginInput{origin:i*60,x:std::array::from_fn(|j|((j as i64+i)%17)as f64/17.),recent:[0.;Y]},target:[2.;Y],normalized_target:[0.5;Y]}).collect::<Vec<_>>();
        let x=rows.iter().map(|r|r.input.x.to_vec()).collect::<Vec<_>>();
        let old=Incumbent::fit(&rows,1.,2.,42).unwrap();let new=fit(&rows,&x,Recipe::Base).unwrap();
        assert_eq!(old.model_bytes().unwrap(),new.to_bytes().unwrap());
        assert_eq!(old.predict(&rows[0].input).to_vec(),new.predict(&x[0]).iter().map(|v|v*2.+1.).collect::<Vec<_>>());
    }
}
