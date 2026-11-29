mod weather{include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/weather.rs"));}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/calendar.rs"));
const Y:usize=24;
struct OriginInput{origin:i64,x:[f64;80]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/autoreg.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let mut rng=42u64;
 let mut random=||{rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;2.*(rng>>11)as f64/9007199254740992.-1.};
 let mut rows=Vec::new();
 for i in 0..260 {
  let origin=i*61*60;let x:[f64;80]=std::array::from_fn(|_|random());let y=0.25*x[71]+0.1*x[76];
  let mut nx:[f64;80]=std::array::from_fn(|_|random());nx[71]=y;for j in 76..80{nx[j]=0.5*x[j];}
  rows.push(TrainingRow{input:OriginInput{origin,x},normalized_target:[y;Y]});
  let z=0.25*nx[71]+0.1*nx[76];rows.push(TrainingRow{input:OriginInput{origin:origin+60,x:nx},normalized_target:[z;Y]});
 }
 for t in [0,360,366*1440,730*1440,weather::minute_limit()-1]{row(&format!("calendar-{t}"),&Calendar::Both.features(t));}
 for label in ["ar-6","ar-24","ar-48","ar-72","arx-6","arx-12","arx-24","arx-36","arx-48","arx-72","var-1","varx-1"]{
  let k=match label{"arx-12"=>Kind::Ar(12,true),"arx-36"=>Kind::Ar(36,true),_=>Kind::parse(label).unwrap()};
  let(m,n,ratio,mse,growth)=fit(&rows,k,10.,2.).unwrap();
  row(&format!("{label}-diagnostics"),&[n as f64,ratio,mse,growth]);
  row(&format!("{label}-beta"),&m.b.iter().flatten().copied().collect::<Vec<_>>());
  row(&format!("{label}-prediction"),&m.normalized(&rows[0].input).map(|v|v*m.sd+m.mean));
 }
}
