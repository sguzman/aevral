//! P08 replay audit: frozen dependence parameters, independently calculated scores.
// No fitting calls. Rank generation is shared with the locked production recipe.
use aevral::{c024_joint as j,c024_joint_input as input,features::tournament::Fold};
use std::{fs,io::{BufRead,BufReader},path::Path};
fn quantiles(mut v:Vec<f64>)->[f64;3]{v.sort_by(f64::total_cmp);[1,5,9].map(|k|v[(k*v.len()).div_ceil(10)-1])}
fn extreme(mut v:[f64;99],y:f64,t:[f64;3])->Vec<f64>{
 v.sort_by(f64::total_cmp);
 let mut result=vec![(v[49]-y).abs(),v.iter().map(|x|(x-y).abs()).sum::<f64>()/99.-v.iter().enumerate().map(|(i,x)|(2.*i as f64-98.)*x).sum::<f64>()/9801.];
 for z in t{result.push((v.iter().filter(|&&x|x>z).count() as f64/99.-f64::from(y>z)).powi(2));}
 result.extend(t.map(|z|f64::from(y>z)));
 for k in [9,4]{result.push(f64::from(y>=v[k]&&y<=v[98-k]));}
 for k in [9,4]{result.push(v[98-k]-v[k]);}
 for k in [9,4]{result.push(f64::from(y<v[k]));}
 for k in [9,4]{result.push(f64::from(y>v[98-k]));}
 result
}
fn score(s:&[[f64;99];24],r:&j::Ranks,y:&j::Vector,lo:[f64;3],hi:[f64;3])->Result<Vec<f64>,String>{
 let mut p=[[0.;24];99];
 for h in 0..24{let mut seen=[false;99];for i in 0..99{let k=r[h][i];if k>=99||seen[k]{return Err("invalid ranks".into())}seen[k]=true;p[i][h]=s[h][k];}
 let mut got=p.map(|v|v[h]);got.sort_by(f64::total_cmp);let mut expected=s[h];expected.sort_by(f64::total_cmp);if got.map(f64::to_bits)!=expected.map(f64::to_bits){return Err("marginal mismatch".into())}}
 let min=|v:&j::Vector|v.iter().copied().fold(f64::INFINITY,f64::min);let max=|v:&j::Vector|v.iter().copied().fold(f64::NEG_INFINITY,f64::max);
 let mut out=extreme(p.map(|v|min(&v)),min(y),lo);out.extend(extreme(p.map(|v|max(&v)),max(y),hi));
 let distance=|a:&j::Vector,b:&j::Vector|{let mut z=0.;for h in 0..24{let d=a[h]-b[h];z+=d*d;}z.sqrt()};
 let mut pair=0.;let mut obs=0.;for i in 0..99{obs+=distance(&p[i],y);for k in 0..i{pair+=distance(&p[i],&p[k]);}}
 out.push(obs/99.-pair/9801.);
 let mut var=0.;for i in 0..24{for k in 0..i{let mut m=0.;for v in &p{m+=(v[i]-v[k]).abs().sqrt();}let d=(y[i]-y[k]).abs().sqrt()-m/99.;var+=d*d;}}out.push(var/276.);Ok(out)
}
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=7{return Err("usage: replay members calibration ensemble year station archived-output".into())}
 let year=&a[4];let id=&a[5];let archive=Path::new(&a[6]);let yr=year.parse::<u64>().map_err(|_|"year")?;
 let site=["KDEN","KLAX","KLGA","KMIA","KORD","KPHX","KSEA","PHNL"].iter().position(|x|*x==id).ok_or("site")?;
 let root=Path::new(&a[1]);let cutoff=Fold::retrospective(year)?.start;
 let prior=input::calibration(root,id,year)?;let eval=input::load(root,id,year)?;
 let model=input::model(Path::new(&a[2]),id,year)?;
 let supports=input::supports(root,Path::new(&a[3]),id,year,&eval,&model)?;
 let res:Vec<_>=prior.iter().map(|r|r.residual).collect();
 let lo=quantiles(prior.iter().map(|r|r.target.iter().copied().fold(f64::INFINITY,f64::min)).collect());
 let hi=quantiles(prior.iter().map(|r|r.target.iter().copied().fold(f64::NEG_INFINITY,f64::max)).collect());
 let lib=j::AnalogLibrary::new(prior.iter().map(|r|r.origin).collect(),prior.iter().map(|r|r.features).collect(),res.clone(),cutoff)?;
 let bytes=fs::read(archive.join("gaussian.bin")).map_err(|e|e.to_string())?;
 if bytes.len()!=9216{return Err("Gaussian size".into())}
 let get=|k:usize|f64::from_le_bytes(bytes[8*k..8*k+8].try_into().unwrap());
 let r:j::Matrix=std::array::from_fn(|i|std::array::from_fn(|k|get(i*24+k)));
 let l:j::Matrix=std::array::from_fn(|i|std::array::from_fn(|k|get(576+i*24+k)));
 for i in 0..24{for k in 0..24{if !r[i][k].is_finite()||!l[i][k].is_finite()||(r[i][k]-r[k][i]).abs()>1e-12||((0..24).map(|h|l[i][h]*l[k][h]).sum::<f64>()-r[i][k]).abs()>1e-12||i==k&&(r[i][k]!=1.||l[i][k]<=0.)||k>i&&l[i][k]!=0.{return Err("invalid frozen Gaussian factor".into())}}}
 let mut lines=BufReader::new(fs::File::open(archive.join("scores.csv")).map_err(|e|e.to_string())?).lines();lines.next().ok_or("header")?.map_err(|e|e.to_string())?;
 let mut checked=0usize;let mut delta=0f64;
 for (row,(support,shift)) in eval.iter().zip(&supports){let shifted=std::array::from_fn(|h|support[h].map(|x|x+shift[h]));
 for (m,name) in ["independent","historical","gaussian","analog"].iter().enumerate(){let mut rng=j::Rng(j::seed(site,yr,row.origin,m as u64+1,0));
 let ranks=match m{0=>j::independent(site,yr,row.origin),1=>j::historical(&res,&mut rng)?,2=>j::gaussian(&l,&mut rng)?,_=>lib.ranks(&row.features)?};
 for (center,values) in [("P13",support),("P13-shift-TM-B",&shifted)]{
 let got=score(values,&ranks,&row.target,lo,hi)?;
 let line=lines.next().ok_or("missing archived row")?.map_err(|e|e.to_string())?;let v:Vec<_>=line.split(',').collect();
 if v.len()!=39||v[0]!=id||v[1]!=year||v[2].parse::<i64>().ok()!=Some(row.origin)||v[3]!=center||v[4]!=*name{return Err("archive identity".into())}
 for (x,old) in got.iter().zip(&v[5..]){let old=old.parse::<f64>().map_err(|_|"archive score")?;let d=(x-old).abs();if !d.is_finite()||d>1e-9{return Err(format!("score mismatch {id} {year} {} {center} {name}: {d}",row.origin))}delta=delta.max(d);checked+=1;}
 }}}
 if lines.next().is_some(){return Err("extra archived rows".into())}
 println!("station,year,origins,score_values,max_abs_difference,status");println!("{id},{year},{},{checked},{delta:.12},pass",eval.len());Ok(())
}
