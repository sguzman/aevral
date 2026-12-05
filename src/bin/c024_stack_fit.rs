//! Chronological pooled P07 stack calibration; never loads assessment predictions.
use aevral::{c024_stack::{self,Stats,Weights},c024_score::{self,Row},weather};
use std::{fs::{self,File},io::BufReader,path::Path};
const SITES:[&str;8]=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"];
const MEMBERS:[&str;10]=["incumbent","E08-L","E08-R","E08-M","MC-C","PT-C","MB-C","SD-C","MM-C","TM-B"];
struct Sample{p:Weights,y:f64,lead:usize,season:usize,spread:f64,mass:f64,site:usize}
fn spread(p:&Weights)->f64{p[..4].iter().copied().fold(f64::NEG_INFINITY,f64::max)-p[..4].iter().copied().fold(f64::INFINITY,f64::min)}
fn season(t:i64)->Result<usize,String>{let s=weather::format_minute(t)?;let m=s.get(5..7).ok_or("invalid date")?.parse::<usize>().map_err(|_|"invalid month")?;match m{12|1|2=>Ok(0),3..=5=>Ok(1),6..=8=>Ok(2),9..=11=>Ok(3),_=>Err("invalid month".into())}}
fn read(p:&Path)->Result<Vec<Row>,String>{c024_score::read(BufReader::new(File::open(p).map_err(|e|e.to_string())?))}
fn weighted_median(rows:&[Sample])->Result<f64,String>{
 let mut a:Vec<_>=rows.iter().map(|r|(r.spread,r.mass)).collect();a.sort_by(|x,y|x.0.total_cmp(&y.0));
 let half=a.iter().map(|x|x.1).sum::<f64>()/2.;let mut c=0.;for(x,w)in a{c+=w;if c>=half{return Ok(x)}}Err("empty spread calibration".into())
}
fn reload(bytes:&[u8],year:i64,recipe:&str)->Result<(f64,Vec<Weights>),String>{
 let mut r=bytes.strip_prefix(b"C024STACK\x01").ok_or("stack magic")?;
 fn take(r:&mut &[u8])->Result<[u8;8],String>{let v=r.get(..8).ok_or("truncated stack")?.try_into().unwrap();*r=&r[8..];Ok(v)}
 if i64::from_le_bytes(take(&mut r)?)!=year{return Err("stack cutoff mismatch".into())}
 let threshold=f64::from_le_bytes(take(&mut r)?);
 let n=u64::from_le_bytes(take(&mut r)?);
 let expected=match recipe{"stack-global"=>1,"stack-lead"=>24,"stack-spread-season"=>8,"stack-city-shrinkage"=>9,_=>return Err("unknown recipe".into())};
 if n!=expected||!threshold.is_finite()||threshold<0.||recipe!="stack-spread-season"&&threshold!=0.{return Err("invalid stack header".into())}
 let mut weights=Vec::new();
 for _ in 0..n{let mut w=[0.;10];for v in &mut w{*v=f64::from_le_bytes(take(&mut r)?);}c024_stack::predict(&w,&[0.;10])?;weights.push(w);}
 if !r.is_empty(){return Err("trailing stack bytes".into())}Ok((threshold,weights))
}
fn infer(recipe:&str,threshold:f64,w:&[Weights],r:&Sample)->Result<f64,String>{
 let k=match recipe{"stack-global"=>0,"stack-lead"=>r.lead-1,"stack-spread-season"=>2*r.season+usize::from(r.spread>threshold),"stack-city-shrinkage"=>1+r.site,_=>return Err("unknown recipe".into())};
 c024_stack::predict(w.get(k).ok_or("missing block")?,&r.p)
}
fn run(root:&Path,year:i64,recipe:&str,out:&Path)->Result<(),String>{
 if ![2025,2026].contains(&year){return Err("invalid assessment cutoff".into())}
 if !["stack-global","stack-lead","stack-spread-season","stack-city-shrinkage"].contains(&recipe){return Err("invalid recipe".into())}
 let cutoff=weather::minute(&format!("{year}-01-01 00:00"))?;
 let mut rows=Vec::new();
 for (site,id) in SITES.iter().enumerate(){for y in 2023..year{
  let all=MEMBERS.iter().map(|m|read(&root.join(format!("c024-oof-{y}-{id}-{m}/output/predictions.csv")))).collect::<Result<Vec<_>,_>>()?;
  for a in &all[1..]{c024_score::paired(&all[0],a)?;}
  let start=weather::minute(&format!("{y}-01-01 00:00"))?;
  let end=weather::minute(&format!("{}-01-01 00:00",y+1))?;
  let mass=1./all[0].len() as f64;
  for(i,r)in all[0].iter().enumerate(){
   if r.origin<start-60||r.origin+1440>=end||r.origin+1440>=cutoff{return Err("noncausal calibration row".into())}
   let p=std::array::from_fn(|k|all[k][i].prediction);
   rows.push(Sample{p,y:r.target,lead:r.lead,season:season(r.origin+60*r.lead as i64)?,spread:spread(&p),mass,site});
  }
 }}
 let threshold=if recipe=="stack-spread-season"{weighted_median(&rows)?}else{0.};
 let n=match recipe{"stack-global"=>1,"stack-lead"=>24,"stack-spread-season"|"stack-city-shrinkage"=>8,_=>unreachable!()};
 let mut stats=vec![Stats::default();n];
 for r in &rows{let k=match recipe{"stack-global"=>0,"stack-lead"=>r.lead-1,"stack-spread-season"=>2*r.season+usize::from(r.spread>threshold),_=>r.site};stats[k].add(r.p,r.y,r.mass)?;}
 let mut weights=Vec::new();let mut details=String::from("block,n,mass,steps,mapping\n");
 if recipe=="stack-city-shrinkage"{
  let s=c024_stack::fit_shared(&stats)?;weights.push(s.common);
  details.push_str(&format!("common,{},{},{},{:.17}\n",rows.len(),stats.iter().map(|s|s.mass).sum::<f64>(),s.steps,s.mapping));
  for(i,w)in s.sites.into_iter().enumerate(){weights.push(w);details.push_str(&format!("{},{},{:.17},{},{:.17}\n",SITES[i],stats[i].n,stats[i].mass,s.steps,s.mapping));}
 }else{for(i,s)in stats.iter().enumerate(){let fit=c024_stack::fit(s)?;weights.push(fit.weights);details.push_str(&format!("{i},{},{:.17},{},{:.17}\n",s.n,s.mass,fit.steps,fit.mapping));}}
 fs::create_dir_all(out).map_err(|e|e.to_string())?;
 let mut bytes=b"C024STACK\x01".to_vec();bytes.extend(year.to_le_bytes());bytes.extend(threshold.to_le_bytes());bytes.extend((weights.len()as u64).to_le_bytes());for w in &weights{for v in w{bytes.extend(v.to_le_bytes());}}
 let mut table=String::from("block,");table.push_str(&MEMBERS.join(","));table.push('\n');
 for(i,w)in weights.iter().enumerate(){table.push_str(&format!("{i},{}\n",w.iter().map(|x|format!("{x:.17}")).collect::<Vec<_>>().join(",")));}
 let (rt,rw)=reload(&bytes,year,recipe)?;
 if rt.to_bits()!=threshold.to_bits()||rw.iter().flatten().map(|v|v.to_bits()).ne(weights.iter().flatten().map(|v|v.to_bits())){return Err("stack reload mismatch".into())}
 for r in &rows{if infer(recipe,threshold,&weights,r)?.to_bits()!=infer(recipe,rt,&rw,r)?.to_bits(){return Err("stack prediction reload mismatch".into())}}
 fs::write(out.join("model.bin"),bytes).map_err(|e|e.to_string())?;fs::write(out.join("weights.csv"),table).map_err(|e|e.to_string())?;fs::write(out.join("convergence.csv"),details).map_err(|e|e.to_string())?;
 fs::write(out.join("metadata.txt"),format!("recipe={recipe}\nassessment_year={year}\ncutoff={cutoff}\nrows={}\nspread_threshold={threshold:.17}\n",rows.len())).map_err(|e|e.to_string())?;
 Ok(())
}
fn probe()->Result<(),String>{
 let start=std::time::Instant::now();let n=32768usize;let mut rows=Vec::with_capacity(n);
 for i in 0..n{let y=15.+10.*((i as f64)*0.013).sin();let p=std::array::from_fn(|k|y+((i as f64)*0.017+(k as f64)*0.8).sin()+0.1*k as f64);rows.push(Sample{p,y,lead:i%24+1,season:i%4,spread:spread(&p),mass:1./n as f64,site:i%8});}
 let threshold=weighted_median(&rows)?;
 let mut g=Stats::default();let mut lead=vec![Stats::default();24];let mut gate=vec![Stats::default();8];let mut site=vec![Stats::default();8];
 for r in &rows{g.add(r.p,r.y,r.mass)?;lead[r.lead-1].add(r.p,r.y,r.mass)?;gate[2*r.season+usize::from(r.spread>threshold)].add(r.p,r.y,r.mass)?;site[r.site].add(r.p,r.y,r.mass)?;}
 let accumulate=start.elapsed().as_secs_f64();let solve=std::time::Instant::now();
 let a=c024_stack::fit(&g)?;for s in lead.iter().chain(&gate){c024_stack::fit(s)?;}let b=c024_stack::fit_shared(&site)?;
 println!("rows={n}");println!("sample_bytes={}",std::mem::size_of::<Sample>());println!("accumulation_seconds={accumulate:.6}");println!("solve_seconds={:.6}",solve.elapsed().as_secs_f64());println!("global_steps={}",a.steps);println!("shared_steps={}",b.steps);Ok(())
}
fn main()->Result<(),String>{let a:Vec<_>=std::env::args().collect();if a.len()==2&&a[1]=="--probe"{return probe()}if a.len()!=5{return Err("usage: c024_stack_fit extracted-root assessment-year recipe output-dir".into())}run(Path::new(&a[1]),a[2].parse().map_err(|_|"invalid year")?,&a[3],Path::new(&a[4]))}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn reload_contract(){
  let mut b=b"C024STACK\x01".to_vec();b.extend(2025i64.to_le_bytes());b.extend(0f64.to_le_bytes());b.extend(1u64.to_le_bytes());for v in c024_stack::U{b.extend(v.to_le_bytes());}
  assert_eq!(reload(&b,2025,"stack-global").unwrap().1,vec![c024_stack::U]);
  assert!(reload(&b,2026,"stack-global").is_err());assert!(reload(&b,2025,"stack-lead").is_err());assert!(reload(&b[..b.len()-1],2025,"stack-global").is_err());
  b.push(0);assert!(reload(&b,2025,"stack-global").is_err());
 }
 #[test]fn seasons(){for(m,s)in [(1,0),(3,1),(6,2),(9,3),(12,0)]{assert_eq!(season(weather::minute(&format!("2024-{m:02}-01 00:00")).unwrap()).unwrap(),s);}}
 #[test]fn weighted_threshold(){let rows:Vec<_>=[(1.,1.),(2.,3.),(3.,1.)].into_iter().map(|(spread,mass)|Sample{p:[0.;10],y:0.,lead:1,season:0,spread,mass,site:0}).collect();assert_eq!(weighted_median(&rows).unwrap(),2.);}
}
