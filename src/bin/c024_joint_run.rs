//! P08 bounded trajectory execution and synthetic CPU qualification.
use aevral::{c024_joint as j,c024_joint_score as s};
use std::time::Instant;
fn evaluate(p:&[j::Vector;j::N],q:&[j::Vector;j::N],y:&j::Vector,lo:[f64;3],hi:[f64;3])->Result<[[f64;34];2],String>{
 let pair=jpair(p);let mut out=[[0.;34];2];
 for (i,paths) in [p,q].into_iter().enumerate(){
 let (a,b)=s::extrema(paths,y,lo,hi)?;
 let mut v=Vec::new();
 for x in [a,b]{v.extend([x.abs_error,x.crps]);v.extend(x.brier);v.extend(x.events.map(|z|z as f64));v.extend(x.coverage.map(|z|z as f64));v.extend(x.width);v.extend(x.lower_miss.map(|z|z as f64));v.extend(x.upper_miss.map(|z|z as f64));}
 // 16 metrics per extreme plus two joint metrics are stored separately below.
 out[i][..32].copy_from_slice(&v);
 out[i][32]=s::energy(paths,y,if i==0{pair}else{jpair(paths)})?;
 out[i][33]=s::variogram(paths,y)?;
 }Ok(out)
}
fn jpair(p:&[j::Vector;j::N])->f64{s::pair_term(p)}
fn probe()->Result<(),String>{
 let n=26000;let count=16;let origins:Vec<_>=(0..n).map(|i|i as i64*60).collect();
 let raw:Vec<j::AnalogFeatures>= (0..n).map(|i|std::array::from_fn(|h|((i*7919+h*104729)%10007)as f64/1000.)).collect();
 let residuals:Vec<j::Vector>=(0..n).map(|i|std::array::from_fn(|h|((i*23+h*71)%211)as f64/20.)).collect();
 let lib=j::AnalogLibrary::new(origins,raw.clone(),residuals.clone(),n as i64*60+1441)?;
 let (_,l)=j::gaussian_fit(&residuals)?;
 let support=std::array::from_fn(|h|std::array::from_fn(|i|h as f64/4.+i as f64/30.));
 let shifted=std::array::from_fn(|h|support[h].map(|x|x+0.1*(h as f64).sin()));
 let y=[5.;j::H];let mut guard=0.;
 println!("method,origins,seconds,projected_2x_8761_seconds");
 for method in 0..4{let start=Instant::now();for k in 0..count{let mut rng=j::Rng(j::seed(0,2025,k*60,method+1,0));
 let ranks=match method{0=>j::independent(0,2025,k*60),1=>j::historical(&residuals,&mut rng)?,2=>j::gaussian(&l,&mut rng)?,_=>lib.ranks(&raw[k as usize*137])?};
 let p=j::paths(&support,&ranks)?;let q=j::paths(&shifted,&ranks)?;
 let a=evaluate(&p,&q,&y,[0.,5.,10.],[0.,5.,10.])?;guard+=a.iter().flatten().sum::<f64>();
 }let sec=start.elapsed().as_secs_f64();println!("{method},{count},{sec},{}",sec/count as f64*8761.*2.);}
 std::hint::black_box(guard);Ok(())
}

fn historical(root:&std::path::Path,cal:&std::path::Path,ensemble:&std::path::Path,year:&str,id:&str,out:&std::path::Path)->Result<(),String>{
 use aevral::{c024_joint_input as input,features::tournament::Fold};
 use std::{fs,io::{BufWriter,Write}};
 let sites=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"];
 let site=sites.iter().position(|s|*s==id).ok_or("unknown station")?;
 let yr=year.parse::<u64>().map_err(|_|"year")?;if ![2025,2026].contains(&yr){return Err("year".into())}
 let cutoff=Fold::retrospective(year)?.start;
 let prior=input::calibration(root,id,year)?;
 let eval=input::load(root,id,year)?;
 let model=input::model(cal,id,year)?;
 let supports=input::supports(root,ensemble,id,year,&eval,&model)?;
 let residuals:Vec<_>=prior.iter().map(|r|r.residual).collect();
 let min=|v:&j::Vector|v.iter().copied().fold(f64::INFINITY,f64::min);
 let max=|v:&j::Vector|v.iter().copied().fold(f64::NEG_INFINITY,f64::max);
 let lo=s::thresholds(prior.iter().map(|r|min(&r.target)).collect())?;
 let hi=s::thresholds(prior.iter().map(|r|max(&r.target)).collect())?;
 let lib=j::AnalogLibrary::new(prior.iter().map(|r|r.origin).collect(),prior.iter().map(|r|r.features).collect(),residuals.clone(),cutoff)?;
 fs::create_dir_all(out).map_err(|e|e.to_string())?;
 let (r,l)=j::gaussian_fit(&residuals)?;
 let mut bytes=Vec::new();for v in r.iter().flatten().chain(l.iter().flatten()){bytes.extend(v.to_le_bytes());}
 fs::write(out.join("gaussian.bin"),&bytes).map_err(|e|e.to_string())?;
 let check=fs::read(out.join("gaussian.bin")).map_err(|e|e.to_string())?;
 if check!=bytes{return Err("Gaussian serialization mismatch".into())}
 let l:j::Matrix=std::array::from_fn(|i|std::array::from_fn(|k|{let a=8*(576+i*24+k);f64::from_le_bytes(check[a..a+8].try_into().unwrap())}));
 fs::write(out.join("metadata.txt"),format!("station={id}\nyear={year}\ncutoff={cutoff}\nprior_origins={}\neval_origins={}\nmin_thresholds={lo:?}\nmax_thresholds={hi:?}\nanalog_mean={:?}\nanalog_sd={:?}\n",prior.len(),eval.len(),lib.moments().0,lib.moments().1)).map_err(|e|e.to_string())?;
 let mut w=BufWriter::new(fs::File::create(out.join("scores.csv")).map_err(|e|e.to_string())?);
 let names=["independent","historical","gaussian","analog"];
 let metrics=["mae","crps","brier10","brier50","brier90","event10","event50","event90","coverage80","coverage90","width80","width90","lower_miss80","lower_miss90","upper_miss80","upper_miss90"];
 write!(w,"station,year,origin,center,method").map_err(|e|e.to_string())?;
 for kind in ["min","max"]{for metric in metrics{write!(w,",{kind}_{metric}").map_err(|e|e.to_string())?;}}
 writeln!(w,",energy,variogram").map_err(|e|e.to_string())?;
 for (row,(support,shift)) in eval.iter().zip(supports.iter()){
 let shifted=std::array::from_fn(|h|support[h].map(|x|x+shift[h]));
 for (method,name) in names.iter().enumerate(){
 let mut rng=j::Rng(j::seed(site,yr,row.origin,method as u64+1,0));
 let ranks=match method{0=>j::independent(site,yr,row.origin),1=>j::historical(&residuals,&mut rng)?,2=>j::gaussian(&l,&mut rng)?,_=>lib.ranks(&row.features)?};
 let p=j::paths(support,&ranks)?;let q=j::paths(&shifted,&ranks)?;
 let scores=evaluate(&p,&q,&row.target,lo,hi)?;
 for (center,v) in ["P13","P13-shift-TM-B"].iter().zip(scores){
 write!(w,"{id},{year},{},{center},{name}",row.origin).map_err(|e|e.to_string())?;
 for x in v{if !x.is_finite(){return Err("nonfinite score".into())}write!(w,",{x:.12}").map_err(|e|e.to_string())?;}
 writeln!(w).map_err(|e|e.to_string())?;
 }
 }
 }
 w.flush().map_err(|e|e.to_string())?;Ok(())
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();match a.get(1).map(String::as_str){Some("probe") if a.len()==2=>probe(),Some("historical") if a.len()==8=>{use std::path::Path;historical(Path::new(&a[2]),Path::new(&a[3]),Path::new(&a[4]),&a[5],&a[6],Path::new(&a[7]))},_=>Err("usage: c024_joint_run probe | historical member-root calibration-root ensemble-root year station output".into())}}
