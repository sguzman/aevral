//! C021 reported EIA-930 demand extraction; no imputation, training, or fitting.
use aevral::weather;
use std::{collections::{BTreeMap,BTreeSet},fs::File,io::{BufRead,BufReader,BufWriter,Write},path::Path};
#[derive(Clone,Debug,PartialEq)]
struct Hour{local:i64,demand:Option<f64>,forecast:Option<f64>}
#[derive(Default)]
struct Archive{rows:BTreeMap<i64,Hour>,conflicts:BTreeSet<i64>,duplicates:usize,selected:usize}
fn csv(line:&str)->Result<Vec<String>,String>{
 let mut fields=Vec::new();let mut field=String::new();let mut chars=line.trim_end_matches('\r').chars().peekable();let mut quoted=false;let mut ended=false;
 while let Some(c)=chars.next(){
  if quoted{if c=='"'{if chars.peek()==Some(&'"'){chars.next();field.push('"')}else{quoted=false;ended=true;}}else{field.push(c);}continue}
  match c{
   ','=>{fields.push(std::mem::take(&mut field));ended=false;},
   '"' if field.is_empty()&&!ended=>quoted=true,
   '"' => return Err("unexpected CSV quote".into()),
   _ if ended=>return Err("unexpected text after closing CSV quote".into()),
   _=>field.push(c)
  }
 }
 if quoted{return Err("unterminated CSV record".into())}
 fields.push(field);Ok(fields)
}
fn timestamp(s:&str)->Result<i64,String>{
 let s=s.trim();let s=s.strip_suffix('Z').unwrap_or(s);
 let cleaned=s.replace('T'," ");
 let pieces=cleaned.split_whitespace().collect::<Vec<_>>();
 if !(2..=3).contains(&pieces.len()){return Err(format!("unsupported EIA timestamp {s:?}"))}
 let d=pieces[0];let date=if d.contains('/'){
  let a=d.split('/').map(str::parse::<i64>).collect::<Result<Vec<_>,_>>().map_err(|e|e.to_string())?;
  if a.len()!=3{return Err(format!("invalid date {d}"))}
  if a[0]>=2000{format!("{:04}-{:02}-{:02}",a[0],a[1],a[2])}else{format!("{:04}-{:02}-{:02}",a[2],a[0],a[1])}
 }else{d.to_owned()};
 let time=pieces[1].split(':').collect::<Vec<_>>();
 if !(2..=3).contains(&time.len()){return Err(format!("invalid hour {s}"))}
 let mut h=time[0].parse::<i64>().map_err(|e|e.to_string())?;
 let m=time[1].parse::<u32>().map_err(|e|e.to_string())?;
 let sec=if time.len()==3{time[2].parse::<f64>().map_err(|e|e.to_string())?}else{0.};
 if m!=0||sec!=0.{return Err(format!("non-hour-ending timestamp {s}"))}
 if pieces.len()==3{
  if !(1..=12).contains(&h){return Err(format!("invalid 12-hour time {s}"))}
  h=h%12+match pieces[2].to_ascii_uppercase().as_str(){"AM"=>0,"PM"=>12,_=>return Err(format!("bad AM/PM time {s}"))};
 }
 if !(0..=24).contains(&h){return Err(format!("hour outside range {s}"))}
 let day=weather::minute(&format!("{date} 00:00"))?;
 Ok(day+h*60)
}
fn value(s:&str)->Result<Option<f64>,String>{
 let s=s.trim();if s.is_empty(){return Ok(None)}
 let n=s.parse::<f64>().map_err(|_|format!("unrecognized MW value {s:?}"))?;
 if !n.is_finite(){return Err(format!("nonfinite MW value {s:?}"))}Ok(Some(n))
}
impl Archive{
 fn ingest(&mut self,r:impl BufRead,name:&str)->Result<(),String>{
  let mut lines=r.lines();let header=lines.next().ok_or("missing CSV header")?.map_err(|e|e.to_string())?;
  let fields=csv(header.trim_start_matches('\u{feff}'))?;
  let find=|key:&str|->Result<usize,String>{let mut i=fields.iter().enumerate().filter(|(_,v)|v==&key).map(|(i,_)|i);let n=i.next().ok_or_else(||format!("{name}: missing exact column {key}"))?;if i.next().is_some(){return Err(format!("{name}: duplicate header {key}"))}Ok(n)};
  let ba=find("Balancing Authority")?;let utc=find("UTC Time at End of Hour")?;let local=find("Local Time at End of Hour")?;let demand=find("Demand (MW)")?;let forecast=find("Demand Forecast (MW)")?;
  let before=self.selected;
  for (i,line) in lines.enumerate(){
   let line=line.map_err(|e|e.to_string())?;if line.trim().is_empty(){continue}
   let v=csv(&line).map_err(|e|format!("{name}:{}: {e}",i+2))?;
   if v.len()!=fields.len(){return Err(format!("{name}:{}: column count mismatch",i+2))}
   if v[ba]!="ERCO"{continue}
   let parse=||->Result<(i64,Hour),String>{Ok((timestamp(&v[utc])?,Hour{local:timestamp(&v[local])?,demand:value(&v[demand])?,forecast:value(&v[forecast])?}))};
   let(t,row)=parse().map_err(|e|format!("{name}:{}: {e}",i+2))?;
   self.selected+=1;
   if self.selected==before+1{println!("sample,{name},{},{},{},{}",v[utc],v[local],v[demand],v[forecast]);}
   if self.conflicts.contains(&t){continue}
   if let Some(old)=self.rows.get(&t){
    if old==&row{self.duplicates+=1;}else{self.conflicts.insert(t);self.rows.remove(&t);}
   }else{self.rows.insert(t,row);}
  }
  if self.selected==before{return Err(format!("{name}: no ERCO rows"))}
  println!("source,{name},{}",self.selected-before);
  Ok(())
 }
}
fn mw(v:Option<f64>)->String{v.map(|v|v.to_string()).unwrap_or_default()}
fn year(y:i64)->Result<i64,String>{weather::minute(&format!("{y}-01-01 00:00"))}
fn run(first:i64,last:i64,out:&Path,paths:&[String])->Result<(),String>{
 if first<2016||last>2025||first>last||paths.len()!=2*(last-first+1)as usize{return Err("expected exactly two half-year balance files per year 2016–2025".into())}
 let mut a=Archive::default();
 for p in paths{let path=Path::new(p);let name=path.file_name().and_then(|v|v.to_str()).ok_or("bad file name")?;a.ingest(BufReader::new(File::open(path).map_err(|e|e.to_string())?),name)?;}
 let mut f=BufWriter::new(File::create(out).map_err(|e|e.to_string())?);
 writeln!(f,"utc_minute,utc_end,local_end,demand_mw,operator_forecast_mw,status").map_err(|e|e.to_string())?;
 println!("coverage,year,expected,observed,absent,conflict,missing_demand,nonpositive_demand,missing_forecast,min_demand,max_demand,offset_other");
 for y in first..=last{
  let(mut observed,mut absent,mut conflict,mut missing,mut nonpositive,mut missing_f,mut other)=(0,0,0,0,0,0,0);
  let(mut min,mut max)=(f64::INFINITY,f64::NEG_INFINITY);
  for t in (year(y)?..year(y+1)?).step_by(60){
   let utc=weather::format_minute(t)?;
   if let Some(r)=a.rows.get(&t){
    observed+=1;if !matches!(t-r.local,300|360){other+=1;}
    if let Some(v)=r.demand{min=min.min(v);max=max.max(v);if v<=0.{nonpositive+=1;}}else{missing+=1;}
    if r.forecast.is_none(){missing_f+=1;}
    writeln!(f,"{t},{utc},{},{},{},reported",weather::format_minute(r.local)?,mw(r.demand),mw(r.forecast)).map_err(|e|e.to_string())?;
   }else{let state=if a.conflicts.contains(&t){conflict+=1;"conflict"}else{absent+=1;"absent"};writeln!(f,"{t},{utc},,,,{state}").map_err(|e|e.to_string())?;}
  }
  let expected=(year(y+1)?-year(y)?)/60;
  println!("coverage,{y},{expected},{observed},{absent},{conflict},{missing},{nonpositive},{missing_f},{min},{max},{other}");
  if observed==0||!min.is_finite()||!max.is_finite(){return Err(format!("no finite reported demand for {y}"))}
 }
 let start=year(first)?;let end=year(last+1)?;
 println!("identity,ERCO,selected,{},duplicates,{},conflicts,{},outside_utc_window,{}",a.selected,a.duplicates,a.conflicts.len(),a.rows.keys().filter(|&&t|t<start||t>=end).count());
 f.flush().map_err(|e|e.to_string())
}
fn main(){
 let a=std::env::args().collect::<Vec<_>>();
 if a.len()<6{eprintln!("usage: eia930_ingest FIRST_YEAR LAST_YEAR OUTPUT_CSV BALANCE_CSV...");std::process::exit(2)}
 let result=run(a[1].parse().unwrap_or(0),a[2].parse().unwrap_or(0),Path::new(&a[3]),&a[4..]);if let Err(e)=result{eprintln!("{e}");std::process::exit(1)}
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn quoting(){assert_eq!(csv("\"a,b\",\"x\"\"y\",,z").unwrap(),["a,b","x\"y","","z"]);assert!(csv("\"abc").is_err());assert!(csv("\"abc\"x").is_err());}
 #[test]fn hours(){let t=weather::minute("2025-01-02 00:00").unwrap();for s in ["2025-01-02 00:00","2025-01-01 24:00","01/02/2025 12:00:00 AM","2025-01-02T00:00:00Z"]{assert_eq!(timestamp(s).unwrap(),t);}assert!(timestamp("2025-01-02 00:30").is_err());assert!(timestamp("2025-02-29 00:00").is_err());}
 #[test]fn raw_fields_only_and_conflict(){
 let h="\"Balancing Authority\",\"UTC Time at End of Hour\",\"Local Time at End of Hour\",\"Demand (MW)\",\"Demand Forecast (MW)\",\"Demand (MW) (Imputed)\"\n";
 let mut a=Archive::default();let data=format!("{h}ERCO,2025-01-01 06:00,2025-01-01 00:00,,30000,29999\nERCO,2025-01-01 06:00,2025-01-01 00:00,,30000,29999\nOTHER,2025-01-01 06:00,2025-01-01 00:00,123,123,123\n");
 a.ingest(data.as_bytes(),"fixture").unwrap();assert_eq!(a.duplicates,1);assert_eq!(a.rows.values().next().unwrap().demand,None);assert_eq!(a.selected,2);
 let b=format!("{h}ERCO,2025-01-01 06:00,2025-01-01 00:00,31000,30000,29999\n");a.ingest(b.as_bytes(),"conflict").unwrap();assert!(a.rows.is_empty());assert_eq!(a.conflicts.len(),1);
 }
}
