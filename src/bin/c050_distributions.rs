//! C050 frozen probabilistic return forecasting, development only.
use std::{collections::BTreeMap,env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
const HS:[usize;4]=[1,6,24,168];
const SYMS:[&str;2]=["BTCUSDT","ETHUSDT"];
const REC:[&str;7]=["normal_static","t5_static","empirical_static","normal_persistence","normal_multiscale","t5_multiscale","empirical_multiscale"];
const Q:[usize;23]=[10,25,50,100,150,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,950,975,990];
const Z:[f64;23]=[-2.3263478740408408,-1.9599639845400545,-1.6448536269514729,-1.2815515655446004,-1.0364333894937898,-0.84162123357291418,-0.67448975019608171,-0.52440051270804089,-0.38532046640756773,-0.25334710313579972,-0.12566134685507402,0.,0.12566134685507416,0.25334710313579972,0.38532046640756773,0.52440051270804067,0.67448975019608171,0.8416212335729143,1.0364333894937898,1.2815515655446004,1.6448536269514722,1.959963984540054,2.3263478740408408];
const T:[f64;23]=[-3.3649299989072179,-2.5705818356363155,-2.0150483733330238,-1.4758840488244813,-1.1557673428942929,-0.91954378024082672,-0.72668684380042259,-0.55942964446936039,-0.40822873307641372,-0.26718086570414512,-0.13217517523168729,0.,0.13217517523168743,0.26718086570414512,0.40822873307641372,0.55942964446936028,0.72668684380042259,0.91954378024082706,1.1557673428942927,1.4758840488244815,2.0150483733330233,2.5705818356363146,3.3649299989072174];
const PI:f64=std::f64::consts::PI;
#[link(name="m")]
extern "C"{fn erfc(x:f64)->f64;}
fn ncdf(x:f64)->f64{0.5*unsafe{erfc(-x/std::f64::consts::SQRT_2)}}
fn tcdf(x:f64)->f64{let a=(x/5_f64.sqrt()).atan();(0.5+a/PI+2.*(2.*a).sin()/(3.*PI)+(4.*a).sin()/(12.*PI)).clamp(0.,1.)}
fn logpdf(z:f64,scale:f64,t:bool)->f64{
 if t{(8./(3.*PI*5_f64.sqrt())).ln()-scale.ln()-3.*(z*z/5.).ln_1p()}
 else{-scale.ln()-0.5*(2.*PI).ln()-0.5*z*z}
}
#[derive(Clone,Copy)]
struct Row{o:i64,y:f64,sp:f64,sm:f64}
struct Fit{mu:f64,sigma:f64,ap:f64,am:f64,ys:Vec<f64>,rs:Vec<f64>}
fn fit(rows:&[Row])->Fit{
 let n=rows.len()as f64;
 let mu=rows.iter().map(|r|r.y).sum::<f64>()/n;
 let sigma=(rows.iter().map(|r|(r.y-mu).powi(2)).sum::<f64>()/n).sqrt();
 let ap=(rows.iter().map(|r|((r.y-mu)/r.sp).powi(2)).sum::<f64>()/n).sqrt();
 let am=(rows.iter().map(|r|((r.y-mu)/r.sm).powi(2)).sum::<f64>()/n).sqrt();
 let mut ys:Vec<_>=rows.iter().map(|r|r.y).collect();
 let mut rs:Vec<_>=rows.iter().map(|r|(r.y-mu)/r.sm).collect();
 assert!([mu,sigma,ap,am].iter().all(|v|v.is_finite())&&rs.iter().all(|v|v.is_finite()));
 ys.sort_by(f64::total_cmp);rs.sort_by(f64::total_cmp);Fit{mu,sigma,ap,am,ys,rs}
}
fn rank(q:usize,n:usize)->usize{(q*n+999)/1000-1}
fn empirical(v:&[f64],loc:f64,scale:f64)->(f64,[f64;23]){
 let n=v.len();let cut=v.partition_point(|r|loc+scale*r<=0.);
 ((n-cut)as f64/n as f64,std::array::from_fn(|i|loc+scale*v[rank(Q[i],n)]))
}
fn pred(f:&Fit,r:&Row,j:usize)->(Option<f64>,Option<f64>,f64,[f64;23]){
 if j==2||j==6{
 let (p,q)=if j==2{empirical(&f.ys,0.,1.)}else{empirical(&f.rs,f.mu,r.sm)};
 return (if j==2{None}else{Some(f.mu)},if j==2{None}else{Some(r.sm)},p,q)
 }
 let sd=match j{0|1=>f.sigma,3=>f.ap*r.sp,4|5=>f.am*r.sm,_=>unreachable!()}.max(1e-6);
 let t=j==1||j==5;let scale=if t{sd*(3_f64/5.).sqrt()}else{sd};
 let p=if t{tcdf(f.mu/scale)}else{ncdf(f.mu/scale)};
 let q=std::array::from_fn(|i|f.mu+scale*if t{T[i]}else{Z[i]});
 (Some(f.mu),Some(scale),p,q)
}
fn main(){
 let a:Vec<_>=env::args().collect();assert_eq!(a.len(),5);
 let mut groups:BTreeMap<(usize,usize,usize),Vec<Row>>=BTreeMap::new();
 for (i,l) in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){
 let l=l.unwrap();if i==0{continue}let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),26);
 let p=match x[1]{"train"=>0,"development"=>1,"assessment"=>continue,_=>panic!("partition")};
 let s=SYMS.iter().position(|&v|v==x[0]).unwrap();let h:usize=x[2].parse().unwrap();let k=HS.iter().position(|&v|v==h).unwrap();
 let o:i64=x[3].parse().unwrap();assert_eq!(o%3600,0);
 assert!(o>=if p==0{1578441600}else{1704067200});assert!(o+h as i64*3600<if p==0{1704067200}else{1735689600});
 let rv:[f64;4]=std::array::from_fn(|j|x[7+4*j].parse().unwrap());
 assert!(rv.iter().all(|v|v.is_finite()&&*v>=0.));
 let sp=rv[k].max(1e-12).sqrt();
 let sm=(0..4).map(|j|[0.5,0.25,0.15,0.10][j]*rv[j]*h as f64/HS[j]as f64).sum::<f64>().max(1e-12).sqrt();
 let y=if p==0{x[22].parse::<f64>().unwrap()}else{0.};assert!(y.is_finite()&&sp.is_finite()&&sm.is_finite());
 let g=groups.entry((s,h,p)).or_default();assert!(g.last().map_or(true,|r|o>r.o));g.push(Row{o,y,sp,sm});
 }assert_eq!(groups.len(),16);
 let mut out=BufWriter::new(File::create(&a[2]).unwrap());
 let mut cal=BufWriter::new(File::create(&a[3]).unwrap());
 let mut syn=BufWriter::new(File::create(&a[4]).unwrap());
 write!(out,"symbol,horizon_hours,recipe,origin_epoch,location,scale,p_positive").unwrap();for q in Q{write!(out,",q{q:03}").unwrap();}writeln!(out).unwrap();
 writeln!(cal,"symbol,horizon_hours,train_n,mu,sigma,a_p,a_m").unwrap();
 writeln!(syn,"family,z,scale,cdf,logpdf").unwrap();
 for t in [false,true]{for z in [-20.,-5.,-1.,0.,1.,5.,20.]{for scale in [1e-6,0.01,1.]{
 let c=if t{tcdf(z)}else{ncdf(z)};let l=logpdf(z,scale,t);assert!(c.is_finite()&&l.is_finite());
 writeln!(syn,"{},{z:.17e},{scale:.17e},{c:.17e},{l:.17e}",if t{"t5"}else{"normal"}).unwrap();
 }}}
 let mut total=0;
 for s in 0..2{for(k,h)in HS.into_iter().enumerate(){
 let tr=&groups[&(s,h,0)];let de=&groups[&(s,h,1)];
 assert_eq!(tr.len(),[32289,32214,31944,29880][k]);assert_eq!(de.len(),[8783,8778,8760,8616][k]);
 let f=fit(tr);
 writeln!(cal,"{},{h},{},{:.17e},{:.17e},{:.17e},{:.17e}",SYMS[s],tr.len(),f.mu,f.sigma,f.ap,f.am).unwrap();
 for r in de{for j in 0..7{
 let (loc,scale,p,q)=pred(&f,r,j);assert!(p.is_finite()&&(0.0..=1.0).contains(&p));assert!(q.iter().all(|v|v.is_finite())&&q.windows(2).all(|v|v[0]<=v[1]));
 write!(out,"{},{h},{},{},",SYMS[s],REC[j],r.o).unwrap();
 if let Some(v)=loc{assert!(v.is_finite());write!(out,"{v:.17e}").unwrap();}write!(out,",").unwrap();
 if let Some(v)=scale{assert!(v.is_finite()&&v>0.);write!(out,"{v:.17e}").unwrap();}
 write!(out,",{p:.17e}").unwrap();for v in q{write!(out,",{v:.17e}").unwrap();}writeln!(out).unwrap();total+=1;
 }}
 }}
 assert_eq!(total,489118);out.flush().unwrap();cal.flush().unwrap();syn.flush().unwrap();
 println!("PASS_DIST_PREDICT 8 56 489118 11249714 zero assessment");
}
#[cfg(test)]mod tests{use super::*;
 #[test]fn symmetry(){for x in [0.,0.1,1.,5.,20.]{assert!((ncdf(x)+ncdf(-x)-1.).abs()<1e-14);assert!((tcdf(x)+tcdf(-x)-1.).abs()<1e-14);}}
 #[test]fn rank_and_ties(){assert_eq!(rank(50,20),0);assert_eq!(rank(50,21),1);let(p,_)=empirical(&[-1.,0.,0.,1.],0.,1.);assert_eq!(p,0.25);}
 #[test]fn quantile_table(){for i in 0..23{assert!((ncdf(Z[i])-Q[i]as f64/1000.).abs()<1e-10);assert!((tcdf(T[i])-Q[i]as f64/1000.).abs()<1e-10);}}
}
