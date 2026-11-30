mod weather{include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/weather.rs"));}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/calendar.rs"));
const Y:usize=24;
const H:usize=72;
const SAMPLE:usize=2048;
struct OriginInput{origin:i64,x:[f64;80]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
trait Predictor{fn predict(&self,x:&OriginInput)->[f64;Y];}
mod qr{use super::*;include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/autoreg.rs"));}
use qr::Qr;
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/smoothing.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let mut rng=42u64;
 let mut random=||{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;2.*(rng>>11)as f64/9007199254740992.-1.};
 let mut rows=Vec::new();
 for i in 0..300 {
  let origin=144000+i*61*60;
  let x:[f64;80]=std::array::from_fn(|_|random());
  let y=0.25*x[71]+0.1*x[70];
  rows.push(TrainingRow{input:OriginInput{origin,x},normalized_target:[y;Y]});
 }
 for (label,kind) in [("ets-ann",Ets::Ann),("ets-aan",Ets::Aan),("ets-aadn",Ets::Aadn),("ets-aaa",Ets::Aaa)]{
  let(p,mse,n,trials)=ets_fit(&rows,kind).unwrap();
  row(&format!("{label}-fit"),&[p.a,p.b,p.g,p.phi,mse,n as f64,trials as f64]);
  row(&format!("{label}-prediction"),&EModel{kind,p,mean:10.,sd:2.}.predict(&rows[0].input));
 }
 for (label,k,p) in [("harmonic-1-ar1",1,1),("harmonic-1-ar6",1,6),("harmonic-2-ar1",2,1),("harmonic-2-ar6",2,6)]{
  let(m,r1,r2)=harmonic_fit(&rows,k,p,10.,2.).unwrap();
  row(&format!("{label}-fit"),&[r1,r2]);
  row(&format!("{label}-beta"),&m.b);
  row(&format!("{label}-ar"),&m.ar);
  row(&format!("{label}-prediction"),&m.predict(&rows[0].input));
 }
}
