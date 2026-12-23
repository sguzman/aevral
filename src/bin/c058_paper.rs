use std::{env,fs::File,io::{BufRead,BufReader,BufWriter,Write}};
#[derive(Clone,Copy)]struct Row{o:i64,r:f64,v:[f64;3]}
fn size(v:f64)->f64{assert!(v.is_finite()&&v>=0.);(0.01/v.max(1e-12).sqrt()).min(1.)}
fn weights(r:Row)->[f64;5]{[0.,1.,size(r.v[0]),size(r.v[1]),size(r.v[2])]}
fn eval(rows:&[Row],k:usize,bps:f64)->[f64;7]{
 let mut gross=0.;let mut turn=0.;let mut exposure=0.;let mut prev=0.;let mut pnl=0.;let mut peak=0_f64;let mut dd=0_f64;let mut sum=0.;let mut sq=0.;
 for (i,&r) in rows.iter().enumerate(){
 let w=weights(r)[k];let entry=(w-prev).abs();let exit=if i+1==rows.len()||rows[i+1].o!=r.o+21600{w}else{0.};
 let g=w*r.r.exp_m1();let tr=entry+exit;let net=g-bps*0.0001*tr;
 gross+=g;turn+=tr;exposure+=w;sum+=net;sq+=net*net;pnl+=net;peak=peak.max(pnl);dd=dd.max(peak-pnl);prev=if exit>0.{0.}else{w};
 }
 let n=rows.len() as f64;assert!(n>0.);[gross,sum,turn,exposure/n,((sq/n-(sum/n).powi(2)).max(0.)).sqrt(),dd,n]
}
fn main(){
 let a:Vec<_>=env::args().collect();if a.get(1).map(String::as_str)==Some("--selftest"){
 assert_eq!(size(0.),1.);let r=Row{o:0,r:0.1,v:[0.01;3]};let z=eval(&[r,Row{o:43200,..r}],1,10.);assert_eq!(z[2],4.);assert!((z[0]-z[1]-0.004).abs()<1e-12);println!("PASS_C058_RUST_SYNTHETIC");return}
 assert_eq!(a.len(),3);let mut groups=[Vec::new(),Vec::new()];
 for (i,l) in BufReader::new(File::open(&a[1]).unwrap()).lines().enumerate(){if i==0{continue}let l=l.unwrap();let x:Vec<_>=l.split(',').collect();assert_eq!(x.len(),6);let s=match x[0]{"BTCUSDT"=>0,"ETHUSDT"=>1,_=>panic!()};
 let o:i64=x[1].parse().unwrap();assert!(o%21600==0);let r:f64=x[2].parse().unwrap();assert!(r.is_finite());
 groups[s].push(Row{o,r,v:[x[3].parse().unwrap(),x[4].parse().unwrap(),x[5].parse().unwrap()]});}
 assert!(!groups[0].is_empty()&&groups[0].iter().map(|r|r.o).eq(groups[1].iter().map(|r|r.o)));
 let mut f=BufWriter::new(File::create(&a[2]).unwrap());
 writeln!(f,"symbol,strategy,bps,n,gross,net,turnover,mean_weight,net_sd,drawdown,delta_full,delta_trailing").unwrap();
 for (s,rows) in groups.iter().enumerate(){for b in [0.,5.,10.,25.]{
 let full=eval(rows,1,b)[1];let trailing=eval(rows,2,b)[1];
 for (k,name) in ["cash","full","trailing","prior","selected"].iter().enumerate(){
 let z=eval(rows,k,b);writeln!(f,"{},{},{:.0},{:.0},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",["BTCUSDT","ETHUSDT"][s],name,b,z[6],z[0],z[1],z[2],z[3],z[4],z[5],z[1]-full,z[1]-trailing).unwrap();
 }}}
 println!("PASS_C058_PAPER 40 zero assessment");
}

