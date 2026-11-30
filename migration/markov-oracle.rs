use std::time::Instant;
const Y:usize=24;
struct OriginInput{origin:i64,x:[f64;80]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/markov.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let mut rng=42u64;
 let mut random=||{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;2.*(rng>>11)as f64/9007199254740992.-1.};
 let mut rows=Vec::new();
 for i in 0..256{
  let origin=144000+(i as i64+if i>=128{1}else{0})*60;
  let mut x=[0.;80];x[71]=random();
  rows.push(TrainingRow{input:OriginInput{origin,x},normalized_target:[0.;Y]});
 }
 let refs:Vec<_>=rows.iter().collect();
 for bins in [2,4,8] {for hourly in [false,true] {
  let m=Model::fit(&refs,bins,hourly,Instant::now()).unwrap();
  let tag=format!("markov-{bins}-{}",if hourly{"hourly"}else{"pooled"});
  row(&format!("{tag}-diagnostics"),&[m.pairs as f64,m.gaps as f64,m.empty as f64,m.row_error]);
  row(&format!("{tag}-thresholds"),&m.thresholds);
  row(&format!("{tag}-means"),&m.means);
  for (i,t) in m.trans.iter().enumerate(){row(&format!("{tag}-transition-{i}"),t);}
  for &i in &[0usize,127,128,255]{row(&format!("{tag}-forecast-{i}"),&m.predict(&rows[i].input).unwrap());}
 }}
}
