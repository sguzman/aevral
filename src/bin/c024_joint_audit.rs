//! Independent aggregation and cohort validation of P08 per-origin scores.
use std::{collections::BTreeMap,io::{BufRead,BufReader},fs::File};
fn main()->Result<(),String>{
 let a:Vec<_>=std::env::args().collect();if a.len()!=4{return Err("usage: c024_joint_audit scores.csv station year".into())}
 let mut lines=BufReader::new(File::open(&a[1]).map_err(|e|e.to_string())?).lines();
 let header=lines.next().ok_or("missing header")?.map_err(|e|e.to_string())?;
 let fields:Vec<_>=header.split(',').collect();if fields.len()!=39||fields[..5]!=["station","year","origin","center","method"]||fields[37..]!=["energy","variogram"]{return Err("bad header".into())}
 let methods=["independent","historical","gaussian","analog"];let centers=["P13","P13-shift-TM-B"];
 let mut groups:BTreeMap<(String,String),(usize,[f64;34])>=BTreeMap::new();
 let mut previous=None;let mut origin=0;let mut count=0usize;let mut events=[0.;6];
 let fold=aevral::features::tournament::Fold::retrospective(&a[3])?;
 for line in lines{let line=line.map_err(|e|e.to_string())?;let p:Vec<_>=line.split(',').collect();if p.len()!=39||p[0]!=a[2]||p[1]!=a[3]{return Err("identity mismatch".into())}
 let t:i64=p[2].parse().map_err(|_|"origin")?;let k=count%8;if k==0{if previous.is_some_and(|x|t<=x)||t%60!=0||t<fold.start-60||t+1440>=fold.end{return Err("invalid cohort".into())}origin=t;previous=Some(t);}
 if t!=origin||p[3]!=centers[k%2]||p[4]!=methods[k/2]{return Err("wrong origin/recipe ordering".into())}
 let v=p[5..].iter().map(|x|x.parse::<f64>().map_err(|_|"score parse")).collect::<Result<Vec<_>,_>>()?;
 if v.iter().any(|x|!x.is_finite()||*x< -1e-10){return Err("invalid score".into())}
 for offset in [0,16]{for i in 2..10{if v[offset+i]>1.||i>=5&&v[offset+i]!=0.&&v[offset+i]!=1.{return Err("invalid probability or event".into())}}
 for i in 0..2{if v[offset+8+i]+v[offset+12+i]+v[offset+14+i]!=1.{return Err("interval partition".into())}}
 if v[offset+10]>v[offset+11]||v[offset+5]<v[offset+6]||v[offset+6]<v[offset+7]{return Err("invalid nesting".into())}}
 let e=[v[5],v[6],v[7],v[21],v[22],v[23]];if k==0{events=e;}else if e!=events{return Err("event mismatch across methods".into())}
 let g=groups.entry((p[3].into(),p[4].into())).or_insert((0,[0.;34]));g.0+=1;for(i,x)in v.iter().enumerate(){g.1[i]+=x;}count+=1;
 }
 if count==0||count%8!=0||groups.len()!=8{return Err("incomplete outcomes".into())}
 println!("station,year,center,method,n,{}",fields[5..].join(","));
 for((c,m),(n,s))in groups{if n!=count/8{return Err("unequal cohorts".into())}print!("{},{},{c},{m},{n}",a[2],a[3]);for(i,x)in s.iter().enumerate(){let index=i%16;let value=if i<32&&(5..8).contains(&index){*x}else{*x/n as f64};print!(",{value:.12}");}println!();}
 Ok(())
}
